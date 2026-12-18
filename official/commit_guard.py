"""Keep official PPO unchanged. Publish checkpoints only after every contributing episode closes."""
import os
from pathlib import Path
import torch
from guard import limits, execute


def install(runner, factor):
    env, alg = runner.env, runner.alg
    raw = env.unwrapped
    step, save, update = env.step, runner.save, alg.update
    if runner.is_distributed or env.clip_actions is not None:
        raise RuntimeError('Expected a single GPU and no additional clipping')
    term = raw.termination_manager
    arm = raw.scene['robot'].actuators['panda_arm']
    action = raw.action_manager.get_term('arm_action')
    assert list(action._joint_names) == [f'panda_joint{i}' for i in range(1,8)]
    vel = arm.actuator_velocity_limit
    runtime = vel * arm.damping / (arm.stiffness * action._scale)
    torch.testing.assert_close(runtime, limits(env.device, 1.).expand_as(runtime))
    cap = runtime[0].clone()*factor if factor else None
    pending = {}
    ticks = 0
    last = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    counts = torch.zeros(5, dtype=torch.long, device=env.device)

    def stage(path, infos=None):
        path = Path(path)
        if path in pending:
            return
        temp = path.with_suffix('.unverified')
        if path.exists() or temp.exists():
            raise FileExistsError(path)
        save(str(temp), infos)
        pending[path] = (temp, ticks)
        print('STAGED', path, ticks, flush=True)

    def check():
        if counts[0].item():
            raise RuntimeError('SOLVER_FAULT: discard all unverified updates and stop')
        if pending:
            minimum = last.min().item()
            for path,(temp, cutoff) in list(pending.items()):
                if minimum >= cutoff:
                    os.replace(temp,path)
                    del pending[path]
                    print('VERIFIED',path,cutoff,ticks,flush=True)

    def guarded(actions):
        nonlocal ticks
        sent = execute(actions,cap)
        out = step(sent)
        ticks += 1
        if ticks == 1:
            ids = term.get_term_cfg('abnormal').func._joint_ids
            soft = raw.scene['robot'].data.soft_joint_vel_limits.torch[:,ids]
            torch.testing.assert_close(soft, vel.expand_as(soft))
            print('SOFT',soft[0].tolist(),flush=True)
        done = out[2].bool()
        last.masked_fill_(done,ticks)
        counts.add_(torch.stack([term.get_term('solver_fault').sum(), done.sum(),
                                 term.get_term('abnormal').sum(),term.get_term('success').sum(),
                                 (sent!=actions).any(-1).sum()]))
        return out

    def guarded_update():
        check()
        print('AUDIT', ticks, counts.tolist(), 'lr', alg.learning_rate, flush=True)
        return update()

    @torch.inference_mode()
    def finish():
        if not pending:
            raise RuntimeError('Missing staged final checkpoint')
        print('TRAIN_END',ticks,counts.tolist(),flush=True)
        obs = env.get_observations()
        for _ in range(int(env.max_episode_length)+1):
            check()
            if not pending:
                return
            obs = guarded(alg.actor(obs, stochastic_output=True))[0]
        raise RuntimeError('Unresolved episode at horizon')

    runner.save = stage
    env.step = guarded
    alg.update = guarded_update
    return finish
