"""Finite-horizon NIST objective with a single minus one on unsuccessful ends."""
from copy import copy
import torch
import torch.distributed as dist


def failure(env):
    """The reward manager scales this indicator by -25 times 0.04 seconds."""
    term=env.termination_manager.get_term
    safety=term('abnormal') | term('assembly_contact_force') | term('oob')
    return (safety | (term('time_out') & ~term('success'))).float()


def configure(cfg):
    step=cfg.sim.dt*cfg.decimation
    assert abs(step-.04)<1.e-8 and abs(cfg.episode_length_s-14.)<1.e-8
    term=copy(cfg.rewards.success_reward)
    assert term.func.__name__=='success_reward' and term.weight==25. and not term.params
    term.func=failure
    term.weight=-25.
    # Keep the solver sanitizer last. A fault also blocks checkpoint release.
    cfg.rewards=dict(failure=term,solver_fault_reward=cfg.rewards.solver_fault_reward)
    cfg.is_finite_horizon=True
    print('FIVE_FAILURE',step,term.weight,'finite',flush=True)


@torch.no_grad()
def initialize(alg,seed):
    """Reuse the policy and learned features, remove the old value scale and Adam history."""
    assert alg.gamma==1. and alg.lam==.9 and not alg.critic.is_recurrent
    head=alg.critic.mlp[-1]
    assert isinstance(head,torch.nn.Linear) and head.out_features==1 and head.bias is not None
    actor=set(alg.actor.parameters())
    critic=set(alg.critic.parameters())
    assert not actor.intersection(critic)
    state=alg.optimizer.state
    assert head.weight in state and head.bias in state
    kept=len(actor.intersection(state))
    assert kept>0
    removed=0
    for p in critic:
        if p in state:
            del state[p]
            removed+=1
    head.weight.zero_()
    head.bias.zero_()
    assert not critic.intersection(state) and len(actor.intersection(state))==kept
    print(f'FAILURE_INIT {seed} {alg.gamma} {alg.lam} {kept} {removed} value_zero',flush=True)


class Ledger:
    """Check actual environment rewards before GAE cuts are added to learner storage."""
    def __init__(self,env,alg):
        raw=env.unwrapped
        assert raw.cfg.is_finite_horizon and env.max_episode_length==350 and alg.gamma==1.
        assert list(raw.reward_manager.active_terms)==['failure','solver_fault_reward']
        self.seed=int(raw.cfg.seed)
        self.counts=torch.zeros(8,device=env.device,dtype=torch.long)

    def record(self,out,safety,success,solver):
        _,reward,flags,extras=out
        assert reward.shape==flags.shape==safety.shape==success.shape==solver.shape
        if 'time_outs' in extras:
            raise ValueError('A finite NIST failure must not receive timeout value bootstrapping')
        done=flags.bool()
        clean=success & ~safety
        timeout=done & ~success & ~safety & ~solver
        expected=done & ~clean & ~solver
        mismatch=(reward != -expected.float()) | ((success|safety)&~done)
        torch._assert_async(~mismatch.any(),'failure reward or terminal event mismatch')
        self.counts.add_(torch.stack((torch.ones_like(done),done,clean,safety,timeout,
                                      success & safety,reward==-1,solver),1).sum(0))

    def report(self,ticks,multi=False):
        # One writer for both ranks avoids interleaving with the PPO audit.
        rank=dist.get_rank() if multi else 0
        table=self.counts.new_zeros((dist.get_world_size() if multi else 1,len(self.counts)))
        table[rank]=self.counts
        if multi:
            dist.all_reduce(table)
        rows=table.tolist()
        for v in rows:
            assert v[0]==4096*ticks and v[1]==v[2]+v[3]+v[4] and v[6]==v[3]+v[4] and v[7]==0
        if not rank:
            print(f'FAILURE_COUNTS {ticks} {rows}',flush=True)
