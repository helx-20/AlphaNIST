"""Use one complete pool to select a fixed number of intact columns for PPO."""
import numpy as np
import torch
from packet_rollout import Intake as Base, TrainingPool, N, T, indices
from pick_select import proportional, systematic
from target_training import fingerprint


def selector(step,rank,n):
    assert 1<=step<=2000 and rank in (0,1) and type(n)==int and n>=1
    rng=np.random.default_rng([118840,step,rank])
    return rng.permutation(4*n),float(rng.random())


def focus(aux):
    """Exactly arm W of pick_select, omitting its two unused control optimizations."""
    assert aux.dtype==np.float64 and aux.ndim==2 and aux.shape[1]==4 and np.isfinite(aux).all()
    w,s,t,mx=aux.T
    assert mx.min()>0 and mx.max()<2.79 and ((w>0)&(w<=mx*(32+1e-10))).all()
    mu=s.mean()/32
    sq=t-2*mu*s+32*mu*mu
    assert sq.min()>0
    score=w*np.sqrt(sq)/32
    lo=np.maximum(.125,mx/11.16)
    pi=proportional(score,lo)
    assert np.all((lo<=pi)&(pi<=1)) and abs(pi.sum()-len(w)/4)<1.e-8 and (mx/(4*pi)).max()<2.8
    return pi


def manifest(bank,step,rank):
    w=bank['weights'].double()
    a=(bank['returns']-bank['values']).double().squeeze(-1)
    assert w.shape==a.shape and w.shape[1]==32 and len(w)%4==0 and (w>0).all()
    aux=torch.stack((w.sum(1),a.sum(1),a.square().sum(1),w.amax(1)),1).contiguous()
    pi=focus(aux.numpy())
    perm,u=selector(step,rank,len(w)//4)
    ids=systematic(pi,perm,u)
    assert len(ids)==len(w)//4 and len(set(ids))==len(ids)
    return aux,pi,ids,u


def correction(raw,pi,ids):
    assert raw.dtype==torch.float32 and raw.shape==(32,len(ids)) and len(pi)==4*len(ids)
    corrected=raw.cpu().double()*torch.from_numpy(.25/pi[ids])
    assert torch.isfinite(corrected).all() and 0<float(corrected.min())<=float(corrected.max())<2.8
    return corrected.float()


def split_counts(tasks,failed,ids):
    assert tasks.ndim==2 and tasks.shape==failed.shape==(len(ids)*4,32)
    assert tasks.min()>=0 and tasks.max()<=4 and failed.dtype==torch.bool
    outside=torch.ones(len(tasks),dtype=torch.int64)
    outside[ids]=0
    k=10*outside[:,None]+5*failed.long()+tasks.long()
    return torch.bincount(k.flatten(),minlength=20).reshape(2,2,5)


class Intake(Base):
    def __init__(self,alg,draw,trial,rank,method,path):
        assert method=='focus'
        super().__init__(alg,draw,trial,rank,'shuffle',path)
        self.method=method

    @torch.no_grad()
    def choose(self,ticks):
        alg,draw,pool=self.alg,self.draw,self.pool
        step=len(self.history)+1
        assert not torch.is_inference_mode_enabled() and ticks==4*T*step and pool.count==3
        assert alg.pool_update==step-1 and self.method=='focus'
        st=alg.storage
        pool.keep_and_clear(st,draw)
        cover=draw.coverage
        roots=cover.root.clone()
        cpu=torch.get_rng_state()
        gpu=torch.cuda.get_rng_state()
        state=[(p,p._version,p.grad) for m in (alg.actor,alg.critic) for p in m.parameters()]
        aux,pi,pick,u=manifest(pool.bank,step,self.rank)
        groups=split_counts(pool.bank['tasks'],pool.bank['failed'],pick)
        idx=indices(pick,step)
        pool.replay(st,draw,pick)
        pool.confirm(st,draw,pick)
        # The only post-replay write to PPO input is this inverse inclusion correction.
        ref=pool.bank['weights'][pick].T
        corrected=correction(ref,pi,pick)
        draw.weights.copy_(corrected)
        assert torch.equal(draw.weights.cpu(),corrected)
        assert all(p._version==v and p.grad is g for p,v,g in state)
        assert torch.equal(cpu,torch.get_rng_state()) and torch.equal(gpu,torch.cuda.get_rng_state())
        assert torch.equal(roots,cover.root) and cover.ticks==ticks
        cover.source_index=idx.to(roots.device)
        assert int(draw.failed.sum())==groups[0,1].sum().item()
        assert (cover.source_index>=cover.roots).all()
        assert (cover.source_index-cover.roots).remainder(N).eq(0).all()
        w=corrected.double()
        stats=dict(step=step,offset=u,ids=torch.from_numpy(pick.astype(np.int32)),aux=aux,
                   pi=torch.from_numpy(pi),groups=groups,weight=float(w.sum()),square=float(w.square().sum()),
                   maximum=float(w.max()),original=float(ref.double().sum()),avg=pool.avg,sd=pool.sd,mass=pool.mass,
                   fixed=fingerprint([corrected.contiguous()]))
        if step==1 or self.trial.updates<=36 or step%100==0:
            stats['proof']=fingerprint([pool.bank[k] for k in ('actions','actions_log_prob','returns','weights','audit_roots','audit_slots','failed')])
            stats['used']=fingerprint([st.actions,st.actions_log_prob,st.returns,draw.weights,cover.roots,cover.slots,draw.failed])
        self.history.append(stats)
        self.pool=TrainingPool()
        self.pool.round=step
