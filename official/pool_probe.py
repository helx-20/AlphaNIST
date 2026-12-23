"""Frozen policy check for each of 25 directed transfers. No PPO updates."""
import json
import os
from pathlib import Path

import torch
import warp as wp
wp.config.enable_backward=False
from rsl_rl.runners import OnPolicyRunner

from pool_clone import MixedClone
from five_banks import OFFICIAL as START
from state_risk import digest


def describe(x):
    assert x.ndim==1 and x.numel()>0 and torch.isfinite(x).all()
    return dict(n=len(x),mean=float(x.double().mean()),median=float(x.median()),max=float(x.max()))


def error(x,s,d):
    return (x[s]-x[d]).abs().reshape(len(s),-1).amax(1)


@torch.inference_mode()
def probe(self,**kwargs):
    from isaaclab_tasks.contrib.nist.utils.reset_state import get_reset_state
    assert not self.is_distributed and self.current_learning_iteration==54001
    assert digest(Path(os.environ['NIST_CONTINUE']))==START and not os.getenv('NIST_SEARCH')
    assert not os.getenv('NIST_RISK_PREFIX') and os.getenv('NIST_REWARD')=='five-official'
    env=self.env
    raw=env.unwrapped
    assert env.num_envs==4096 and env.clip_actions is None and float(os.environ['NIST_CAP'])==0
    actor=self.alg.actor.eval()
    obs=env.get_observations()
    terms=raw.termination_manager.get_term
    for _ in range(32):
        obs=env.step(actor(obs,stochastic_output=True))[0]
        assert not terms('solver_fault').any()
    clone=MixedClone(raw)
    a=clone.acc
    ids=a.sampled_cells%5
    n=64
    # Each source has five twins, exactly one in each destination class.
    choices=[torch.where((ids==i)&(raw.episode_length_buf>3))[0] for i in range(5)]
    assert min(map(len,choices))>=n*6
    s=torch.cat([x[:n].repeat(5) for x in choices])
    d=torch.cat([choices[j][n*(1+i):n*(2+i)] for i in range(5) for j in range(5)])
    assert len(torch.cat([s,d]).unique())==n*30
    orig=ids[s]*5+ids[d]
    cross=ids[s]!=ids[d]
    assert (torch.bincount(orig,minlength=25)==n).all() and cross.sum()==20*n
    before=get_reset_state(raw,s,a.reset_assets,True)
    # Keep this diagnostic even if a bad variant triggers an assertion on the copy.
    deltas={k:int((v[s]!=v[d]).any(1)[cross].sum()) for k,v in clone.model.items()}
    print('PRE_COPY',deltas,flush=True)
    assert deltas['body_variant']==deltas['shape_source_ptr']==20*n
    # Each distinct task changes the pair of Newton shape sources, not a global MuJoCo mesh ID.
    assert torch.unique(clone.model['shape_source_ptr'][s],dim=0).shape[0]==5
    clone.copy(s,d,obs)
    after=get_reset_state(raw,d,a.reset_assets,True)
    copy_err=(after-before).abs().amax(1)
    assert torch.isfinite(copy_err).all() and copy_err.max()<=2.e-5,describe(copy_err)
    # Verify raw observations obtained by advancing physics, not only copied buffers.
    act=actor(obs,stochastic_output=True)
    act[d]=act[s]
    obs,reward,done,_=env.step(act)
    assert not terms('solver_fault').any()
    pairs={}
    for k in ('success','time_out','abnormal','assembly_contact_force','oob','solver_fault'):
        v=terms(k)
        pairs[k]=int((v[s]!=v[d]).sum())
    pairs['done']=int((done[s]!=done[d]).sum())
    keep=~(done[s].bool()|done[d].bool())
    assert keep.shape==s.shape
    finite={k:error(x,s[keep],d[keep]) for k,x in obs.items()}
    reward_err=error(reward,s,d)
    groups=[]
    for t in range(25):
        selected=orig==t
        live=selected[keep]
        groups.append(dict(source=t//5,destination=t%5,pairs=int(selected.sum()),live=int(live.sum()),
                           initial=describe(copy_err[selected]),reward=describe(reward_err[selected]),
                           observation={k:describe(v[live]) for k,v in finite.items()}))
    def aggregate(ix):
        return {k:describe(v[ix[keep]]) for k,v in finite.items()}
    result=dict(model=START,seed=int(raw.cfg.seed),lanes=env.num_envs,per_pair=n,precopy_different=deltas,
                contacts='Newton',checked=clone.parts,copy_error=describe(copy_err),termination_mismatch=pairs,
                same=aggregate(~cross),cross=aggregate(cross),results=groups)
    clone.restore(torch.ones(raw.num_envs,dtype=torch.bool,device=env.device))
    assert torch.equal(clone.mu,clone.base.orig_mu) and torch.equal(clone.friction,clone.base.orig_friction)
    print('TRANSFER_STATS',pairs,result['same'],result['cross'],flush=True)
    path=Path(os.environ['NIST_POOL_REPORT'])
    with path.open('x') as f:
        json.dump(result,f,allow_nan=False,indent=2)
        f.write('\n')
    from pool_check import review
    print('DIRECTIONS',review(result),flush=True)
    # Absolute sanity bounds and a same-task comparison on componentwise errors.
    for k in finite:
        one,two=result['same'][k],result['cross'][k]
        assert two['median']<=max(2.e-5,4*one['median'])
        assert two['mean']<=max(2.e-4,4*one['mean'])
    print('END_TRANSFER',digest(path),flush=True)


if __name__=='__main__':
    OnPolicyRunner.learn=probe
    import commit_guard
    commit_guard.install=lambda runner,factor:lambda:None
    import train
