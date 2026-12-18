"""NIST adapter for the pinned feed-forward RSL PPO runner."""
from copy import copy
import torch
from tensordict import TensorDict


def limits(device, factor):
    if not 0 < factor <= 1:
        raise ValueError(factor)
    kp = torch.tensor([600.]*4+[250.,150.,50.], device=device)
    kd = torch.tensor([50.]*4+[30.,25.,15.], device=device)
    scale = torch.tensor([.02]*6+[.2], device=device)
    velocity = torch.tensor([2.175]*4+[2.61]*3, device=device)
    return factor * velocity * kd / (kp * scale)


def execute(a, bound):
    if a.shape[-1] != 8:
        raise ValueError(a.shape)
    if bound is None:
        return a
    return torch.cat((a[..., :7].clamp(-bound, bound), a[..., 7:]), -1)


class EpisodeQueue:
    """Never release an unfinished episode, even across PPO rollout boundaries."""
    def __init__(self):
        self.pending = None

    def release(self, batch):
        if self.pending is not None:
            batch = torch.cat((self.pending, batch), 0)
        done, fault = batch['done'], batch['fault']
        # Chronological interleaved streams. Previous pending rows precede all new ones.
        stream = batch['stream']
        order = stream.argsort(stable=True)
        s = stream[order]
        end = done[order]
        idx = torch.arange(len(order), device=s.device)
        nxt = torch.where(end, idx, len(order)).flip(0).cummin(0).values.flip(0)
        safe = nxt.clamp_max(len(order)-1)
        closed = (nxt < len(order)) & (s == s[safe])
        bad = closed & fault[order[safe]]
        self.pending = batch[order[~closed]]
        return batch[order[closed & ~bad]], bad.sum()


def install(runner, factor):
    env, alg = runner.env, runner.alg
    if alg.actor.is_recurrent or alg.critic.is_recurrent or alg.rnd or runner.is_distributed:
        raise RuntimeError('Single-device feed-forward PPO only')
    q = EpisodeQueue()
    cap = limits(env.device, factor) if factor else None
    term = env.unwrapped.termination_manager
    robot = env.unwrapped.scene['robot']
    arm = robot.actuators['panda_arm']
    action = env.unwrapped.action_manager.get_term('arm_action')
    assert list(action._joint_names) == [f'panda_joint{i}' for i in range(1,8)]
    vel = arm.actuator_velocity_limit
    expected = limits(env.device, 1.)
    runtime = vel * arm.damping / (arm.stiffness * action._scale)
    torch.testing.assert_close(runtime, expected.expand_as(runtime))
    if factor:
        cap = runtime[0].clone() * factor
    window = 0
    step, update = env.step, alg.update
    faults, clips = [], []
    def guarded(actions):
        sent = execute(actions, cap)
        clips.append((sent != actions).any(-1).sum())
        result = step(sent)
        if window == 0 and not faults:
            ids = term.get_term_cfg('abnormal').func._joint_ids
            soft = robot.data.soft_joint_vel_limits.torch[:, ids]
            print('SOFT', soft[0].tolist(), 'ACTUATOR', vel[0].tolist(), 'UNIT', runtime[0].tolist(), flush=True)
            torch.testing.assert_close(soft, vel.expand_as(soft))
        faults.append(term.get_term('solver_fault').clone())
        return result
    env.step = guarded

    def filtered_update():
        nonlocal window
        st = alg.storage
        T, N = st.dones.shape[:2]
        fault = torch.stack(faults)
        done = st.dones.squeeze(-1).bool()
        if fault.shape != done.shape or (fault & ~done).any():
            raise RuntimeError('Invalid solver fault alignment')
        # Retain the original 32-step bootstrap and GAE. Reconstruct raw advantage
        # so normalization uses only eligible transitions in the released batch.
        fields = dict(observations=st.observations, values=st.values, returns=st.returns,
                      actions=st.actions, actions_log_prob=st.actions_log_prob,
                      done=done, fault=fault,
                      stream=torch.arange(N, device=done.device).expand(T,N))
        fields['birth'] = torch.full((T,N), window, device=done.device)
        window += 1
        for i, p in enumerate(st.distribution_params):
            fields[f'p{i}'] = p
        ready, dropped = q.release(TensorDict(fields, batch_size=[T,N]).flatten(0,1))
        n = len(ready)
        print('FILTER', T*N, 'ready', n, 'pending', len(q.pending), 'faults', fault.sum().item(),
              'dropped_steps', dropped.item(), 'clipped', torch.stack(clips).sum().item(), flush=True)
        faults.clear()
        clips.clear()
        if n < alg.num_mini_batches:
            st.clear()
            return {}, {}
        valid = copy(st)
        valid.num_envs, valid.num_transitions_per_env = n, 1
        for key in ('observations','values','returns','actions','actions_log_prob'):
            setattr(valid, key, ready[key].unsqueeze(0))
        valid.distribution_params = tuple(ready[f'p{i}'].unsqueeze(0) for i in range(len(st.distribution_params)))
        adv = valid.returns - valid.values
        valid.advantages = adv if alg.normalize_advantage_per_mini_batch else (adv-adv.mean())/(adv.std()+1e-8)
        with torch.inference_mode(), torch.random.fork_rng(devices=[torch.device(env.device).index or 0]):
            # Probe a bounded subsample; restore RNG so telemetry cannot change sampling.
            ix = torch.randperm(n, device=done.device)[:4096]
            age = window - 1 - ready['birth'][ix]
            alg.actor(ready['observations'][ix], stochastic_output=True)
            old = tuple(p[0,ix] for p in valid.distribution_params)
            kl = alg.actor.get_kl_divergence(old, alg.actor.output_distribution_params).reshape(-1)
            print('AGE_KL', [(int(m.sum()),float(kl[m].mean()) if m.any() else None)
                             for m in (age==0, age==1, age>=2)], 'lr',alg.learning_rate, flush=True)
        alg.storage = valid
        try:
            return update()
        finally:
            alg.storage = st
            st.clear()
    alg.update = filtered_update
