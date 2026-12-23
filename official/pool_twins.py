"""Hold source and actions fixed. Check same-task and cross-task twins on a shared source."""
import json
import os
from pathlib import Path
import torch
import warp as wp
wp.config.enable_backward=False
from rsl_rl.runners import OnPolicyRunner

from pool_clone import MixedClone
from five_banks import OFFICIAL
from state_risk import digest


def force(raw):
    f=raw.scene.sensors['assembly_contact'].data.force_matrix_w.torch
    return torch.linalg.norm(f,dim=-1).flatten(1).amax(1)


def delta(x,a,b):
    return (x[a]-x[b]).abs().reshape(len(a),-1).amax(1)


@torch.inference_mode()
def check(self,**kwargs):
    from isaaclab_tasks.contrib.nist.utils.reset_state import get_reset_state
    assert self.current_learning_iteration==54001 and digest(Path(os.environ['NIST_CONTINUE']))==OFFICIAL
    assert not self.is_distributed and not os.getenv('NIST_SEARCH')
    env=self.env
    raw=env.unwrapped
    assert env.num_envs==4096 and env.clip_actions is None
    assert os.getenv('NIST_REWARD')=='five-official' and float(os.environ['NIST_CAP'])==0
    actor=self.alg.actor.eval()
    flags=raw.termination_manager.get_term
    seed=int(raw.cfg.seed)
    assert seed in (206,207)
    generator=torch.Generator(device=raw.device).manual_seed(810000+seed)
    obs=env.get_observations()
    clone=MixedClone(raw)
    a=clone.acc
    out=[]
    for rep in range(16):
        if rep:
            obs,_=env.reset()
        warm=(12,24,32,40,48,56,64,72)[rep%8]
        for _ in range(warm):
            obs=env.step(actor(obs,stochastic_output=True))[0]
            assert not flags('solver_fault').any()
        source,other=(1,3) if rep<8 else (3,1)
        task=a.sampled_cells%5
        def candidates(i):
            ix=torch.where((task==i)&(raw.episode_length_buf>3))[0]
            return ix[torch.randperm(len(ix),device=ix.device,generator=generator)]
        x,y=candidates(source),candidates(other)
        n=min(len(x)//2,len(y),320)
        assert n>=64
        s,u,v=x[:n],x[n:2*n],y[:n]
        pair=torch.cat((u,v))
        repeated=s.repeat(2)
        assert (task[s]==task[u]).all() and (task[s]!=task[v]).all()
        before=get_reset_state(raw,s,a.reset_assets,True)
        contact=force(raw)[s]
        age=raw.episode_length_buf[s].clone()
        orig=raw.scene.env_origins
        if hasattr(orig,'torch'):
            orig=orig.torch
        offsets=[torch.linalg.vector_norm(orig[s]-orig[t],dim=1) for t in (u,v)]
        clone.copy(repeated,pair,obs)
        copy=get_reset_state(raw,pair,a.reset_assets,True)
        err=(copy-before.repeat(2,1)).abs().amax(1)
        assert torch.isfinite(err).all() and err.max()<=2.e-5
        keep=torch.ones(n,dtype=torch.bool,device=s.device)
        rows=[]
        for step in range(1,9):
            act=actor(obs,stochastic_output=True)
            act[pair]=act[repeated]
            obs,reward,done,_=env.step(act)
            assert not flags('solver_fault').any()
            bits=torch.zeros_like(done,dtype=torch.long)
            for j,k in enumerate(('success','time_out','abnormal','assembly_contact_force','oob','solver_fault')):
                bits+=flags(k).long()*(1<<j)
            live=keep&(~done[s].bool())&(~done[u].bool())&(~done[v].bool())
            block=[keep,live,force(raw)[s],done[s],bits[s]]
            for dst in (u,v):
                block.extend([done[dst],bits[dst],delta(reward,s,dst),delta(obs['policy'],s,dst),
                              delta(obs['perception'],s,dst)])
            rows.append(torch.stack(block,dim=1).double())
            keep=live
        data=torch.stack(rows).cpu()
        base=torch.stack([s,u,v,contact,age,*offsets,*err.chunk(2)],1).double().cpu()
        assert torch.isfinite(base).all() and torch.isfinite(data).all()
        out.append(dict(rep=rep,warm=warm,source=source,other=other,data=data,base=base))
        print('REPLAY',rep,n,int((contact>0).sum()),int(keep.sum()),float(err.max()),flush=True)
        clone.restore(torch.ones(raw.num_envs,dtype=torch.bool,device=raw.device))
    p=Path(os.environ['NIST_POOL_REPORT'])
    with p.open('xb') as f:
        torch.save(dict(model=OFFICIAL,seed=seed,records=out),f)
    print('END_TWINS',digest(p),flush=True)


if __name__=='__main__':
    OnPolicyRunner.learn=check
    import commit_guard
    commit_guard.install=lambda runner,factor:lambda:None
    import train
