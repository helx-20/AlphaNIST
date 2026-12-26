"""Frozen intervention on a block of policy noise; no PPO update or outcome filtering."""
import os
from pathlib import Path
import json
import torch
import torch.distributed as dist
from cycle_rollout import begin
from mirror_noise import snapshot, replay
from mirror_order import triple, MirrorOrder
from refit_head import scores, load_refit, OLD
from refit_run import MODEL, HOLD
from fork_head import load_frozen
from stream_order import FIRST, FULL, END, CLOCK, CHECK
from state_risk import digest
from target_training import fingerprint

WIDTHS = (0, 1, 1, 1, 1, 4, 8, 0)
MODES = ('learned', 'risk', 'random', 'middle')


def couple(eps, ids, age, widths, live):
    """A=(a,u), B=(b,u), C=(b,v). Keep native samples outside paired lifetimes."""
    a, b, c = ids.T
    prefix = age < widths
    abc = live[:, 0] & live[:, 1] & ~prefix
    bc = live[:, 1] & live[:, 2] & prefix
    out = eps.clone()
    out[b] = torch.where(abc[:, None], eps[a], eps[b])
    out[c] = torch.where(bc[:, None], eps[b], eps[c])
    return out, abc, bc


class Intervene:
    def __init__(self, device, seed):
        self.ids = torch.empty(0, 3, device=device, dtype=torch.long)
        self.live = self.ids.bool()
        self.end = self.length = self.ids.clone()
        self.age = self.width = self.ids[:, 0].clone()
        self.pay = self.length.double()
        self.matches = self.ids[:, :2].clone()
        self.start = []
        self.rng = torch.Generator(device=device).manual_seed(seed+11)
        self.widths = torch.tensor(WIDTHS, device=device)
        self.rand = torch.Generator(device=device).manual_seed(seed+13)

    def add(self, pick, state, src, obs, k):
        ids = triple(pick)
        assert torch.equal(ids[:, 0], src)
        assert ids.unique().numel() == ids.numel()
        n = len(ids)
        width = self.widths[torch.randint(len(WIDTHS), (n,), device=src.device, generator=self.rng)]
        self.ids = torch.cat([self.ids, ids])
        assert self.ids[:, 1:].unique().numel() == 2*len(self.ids)
        self.live = torch.cat([self.live, torch.ones_like(ids, dtype=torch.bool)])
        self.age = torch.cat([self.age, torch.zeros_like(width)])
        self.width = torch.cat([self.width, width])
        self.length = torch.cat([self.length, torch.zeros_like(ids)])
        self.end = torch.cat([self.end, torch.full_like(ids, -1)])
        self.pay = torch.cat([self.pay, torch.zeros_like(ids, dtype=torch.double)])
        self.matches = torch.cat([self.matches, torch.zeros_like(ids[:, :2])])
        self.start.append(dict(t=k, width=width.cpu(), lanes=ids.cpu(), **state,
                               policy=obs['policy'][src].cpu(), cloud=obs['perception'][src].cpu()))

    def act(self, alg, obs, k):
        device = self.ids.device
        state = snapshot(device)
        action = alg.act(obs)
        after = snapshot(device)
        tx = alg.transition
        mu, sd = tx.distribution_params
        assert mu.shape == (FULL, 8) and action.data_ptr() == tx.actions.data_ptr()
        eps = replay(mu, sd, action, state, after)
        linked, ab, bc = couple(eps, self.ids, self.age, self.width, self.live)
        self.matches[:, 0] += ab
        self.matches[:, 1] += bc
        action.copy_(mu+sd*linked)
        torch._assert_async(torch.isfinite(action).all(), 'bad action')
        if k in CLOCK:
            rec = self.start[-1]
            ix = self.ids[self.age == 0]
            assert torch.equal(ix.cpu(), rec['lanes'])
            rec.update(mu=mu[ix].cpu(), sd=sd[ix].cpu(), eps=linked[ix].cpu(), act=action[ix].cpu())
            for p in (mu, sd):
                torch.testing.assert_close(p[ix[:, 0]], p[ix[:, 1]], atol=1.e-5, rtol=0.)
                torch.testing.assert_close(p[ix[:, 0]], p[ix[:, 2]], atol=1.e-5, rtol=0.)
        tx.actions_log_prob = alg.actor.get_output_log_prob(action).detach()
        assert torch.equal(snapshot(device), after)
        return action

    def finish_step(self, done, success, unsafe, reward):
        hit = self.live & done[self.ids]
        reason = torch.where(unsafe, 1, torch.where(success, 0, 2))
        self.pay += (.995**self.length.double())*reward[self.ids].double()*self.live
        self.length += self.live
        self.end = torch.where(hit, reason[self.ids], self.end)
        self.live &= ~hit
        self.age += 1

    def finish(self):
        assert not self.live.any() and (self.end >= 0).all()
        assert self.pay.isfinite().all() and (self.length > 0).all()
        ab = (self.length[:, :2].amin(1)-self.width).clamp_min(0)
        bc = torch.minimum(self.length[:, 1:].amin(1), self.width)
        assert torch.equal(self.matches, torch.stack([ab, bc], 1))
        age = torch.cat([p['ages'] for p in self.start])
        assert (self.length.cpu()+age[:, None] <= 350).all()
        return dict(events=self.start, steps=self.length.cpu(), outcome=self.end.cpu(),
                    discounted=self.pay.cpu(), shared=self.matches.cpu())


def choose(alg, obs, head, rule, tick, age, w, mode, rng):
    x = torch.cat([obs['policy'], obs['perception'].reshape(FULL, 768, 3)[:, ::16].flatten(1)], 1)
    v = alg.critic(obs).flatten()
    extra = {}
    pred, z = scores(*head, x, v, age, w, observe=extra)
    risk = extra['risk81'][:, 2].to(z.device).double()
    other = {'risk': risk+1., 'middle': risk*(1.-risk)+1.}
    if mode == 'random':
        z[:, 1] = torch.rand(FULL, generator=rng, device=z.device, dtype=z.dtype)+1.
    elif mode != 'learned':
        z[:, 1] = other[mode]
    pick = rule.choose(tick, age, z)
    s = pick.source[::2]
    data = dict(ages=age[s].cpu(), w=w[s].cpu(), value=v[s].cpu(), risk=risk[s].cpu(),
                pred=pred[s].cpu(), fresh=pick.fresh, eligible=rule.diag['eligible'], cap=pick.k)
    return pick, s, data


@torch.no_grad()
def sample(runner, copier, head, i, rank, mode):
    env, alg = runner.env, runner.alg
    raw = env.unwrapped
    get = raw.termination_manager.get_term
    acc = copier.acc
    draw = acc.target_training.draw
    obs, order, _, _, entry = begin(env, copier, i, rank)
    rule = MirrorOrder(order, i, rank, 8, source='new8')
    ctrl = Intervene(order.device, entry['seed'])
    err = order.new_zeros(())
    assert (alg.gamma, alg.lam, alg.entropy_coef) == (.995, .9, .006)
    assert not alg.rnd and not alg.actor.is_recurrent and not alg.critic.is_recurrent
    for k in range(END):
        if k in CHECK:
            w = draw.ratio[acc.sampled_slots.long()]
            p, s, z = choose(alg, obs, head, rule, k, raw.episode_length_buf.long(), w, mode, ctrl.rand)
            if k in CLOCK:
                z.update(slot=acc.sampled_slots[s].cpu(), task=(acc.sampled_cells[s].long()%5).cpu())
                ctrl.add(p, z, s, obs, k)
                if len(s):
                    copier.copy(p.source, p.destination, obs)
        act = alg.act(obs) if k < FIRST else ctrl.act(alg, obs, k)
        draw.tick = k+1
        obs, reward, ended, extras = env.step(act)
        err += get('solver_fault').long().sum()
        terminal = ended.flatten().bool()
        if k >= FIRST:
            unsafe = get('abnormal') | get('assembly_contact_force') | get('oob')
            ctrl.finish_step(terminal, get('success'), unsafe, reward.flatten())
        alg.process_env_step(obs, reward, ended, extras)
        copier.restore(terminal)
        if k%32 == 31:
            assert alg.storage.step == 32
            alg.storage.clear()
    assert int(err) == 0, ('SOLVER_FAULT',int(err))
    full = ctrl.finish()
    assert rule.finish() == len(full['steps'])
    entry.update(mode=mode, n=len(full['steps']), solver=int(err), draws=draw.total)
    return entry, full


def measure(runner, trial):
    from pool_clone import MixedClone
    from weighted_ppo import validate
    from more_plan import START, TABLE
    from grow_source import check_law
    assert trial.name == 'growplain' and dist.get_world_size() == 2 and trial.first == 74
    rank = dist.get_rank()
    alg = runner.alg
    validate(alg)
    assert runner.current_learning_iteration == 72001 and runner.env.clip_actions is None
    alg.train_mode()
    copier = MixedClone(runner.env.unwrapped)
    target = copier.acc.target_training
    check_law(trial.name,target.draw.p,target.draw.q,target.draw.ratio)
    risk = target.proposal['risk']
    device = runner.env.device
    path = Path(os.environ['NIST_TARGET_DIR'])
    start, blocks = int(os.environ['FROZEN_BEGIN']), int(os.environ['FROZEN_COUNT'])
    assert os.environ['FROZEN_ARM'] == 'judge' and start >= 30000
    old = load_frozen(os.environ['FORK_FILE'], OLD, device)
    new = load_refit(os.environ['REFIT_FILE'], MODEL, old, device)
    assert new['holdout'] == HOLD
    get_state = lambda:fingerprint([*alg.actor.state_dict().values(), *alg.critic.state_dict().values()])
    initial = get_state()
    assert (old['actor'],old['law'],old['risk'],old['nets']) == (START,TABLE,risk,initial)
    print('FROZEN_START',rank,START,TABLE,risk,initial,blocks,start,flush=True)
    for i in range(start,start+blocks):
        mode = MODES[(i-start)%len(MODES)]
        entry, full = sample(runner, copier, (old,new), i, rank, mode)
        assert get_state() == initial
        entry.update(actor=START, table=TABLE, risk=risk, nets=initial, head=MODEL)
        pack=path/f'fit-{i}-{rank}.pt'
        with pack.open('xb') as f:
            torch.save(full,f)
        entry['file']=digest(pack)
        with (path/f'block-{i}-{rank}.json').open('x') as f:
            json.dump(entry,f,sort_keys=True,allow_nan=False)
        print('FROZEN_BLOCK',rank,i,mode,entry['n'],int((full['outcome']!=0).sum()),
              round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    dist.barrier()
    print('FROZEN_END',rank,blocks,initial,flush=True)
