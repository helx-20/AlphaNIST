"""After four 32-step rollouts, gather subsegments without changing the stored targets."""
import numpy as np
import torch
from target_training import fingerprint
from wpick_rollout import Intake as Whole, TrainingPool, N, T, selector
from piece_select import systematic, unpack
from pick_select import proportional

UNIT = 8


def positions(rows,step,n):
    """Map column-major candidate rows back to physical [simulator time, lane] indices."""
    assert 1<=step<=2000 and rows.shape==(32*n,) and rows.dtype==np.int64
    assert rows.min()>=0 and rows.max()<128*n and len(np.unique(rows))==len(rows)
    col,dt=np.divmod(rows,32)
    batch,lane=np.divmod(col,n)
    ix=(((step-1)*4+batch)*32+dt)*n+lane
    return torch.from_numpy(ix.reshape(n,32).T.copy())


def choose_rows(weights,advantage,step,rank,t):
    assert weights.shape==advantage.shape and weights.ndim==2 and weights.shape[1]==32
    assert weights.dtype==advantage.dtype==np.float32 and len(weights)%4==0 and t in (1,8)
    assert 0<weights.min()<=weights.max()<2.79 and np.isfinite(advantage).all()
    w=weights.astype(np.float64).reshape(-1,t)
    a=advantage.astype(np.float64).ravel()
    lower=np.maximum(.125,w.max(1)/11.16)
    e=np.square(a-a.mean()).reshape(-1,t).sum(1)
    score=w.mean(1)*np.sqrt(e)
    score[score==0]=1.e-15
    pi=proportional(score,lower)
    perm,u=selector(step,rank,len(w)//4)
    ids=systematic(pi,perm,u)
    rows=(ids[:,None]*t+np.arange(t)).ravel()
    fixed=(w[ids]*(.25/pi[ids])[:,None]).astype(np.float32).ravel()
    assert np.isfinite(fixed).all() and 0<fixed.min()<=fixed.max()<2.8
    return pi,ids,rows,fixed,u


def counts(tasks,failed,rows):
    assert tasks.ndim==2 and failed.shape==tasks.shape and tasks.shape[1]==32
    assert tasks.numel()==len(rows)*4 and tasks.min()>=0 and tasks.max()<=4 and failed.dtype==torch.bool
    k=(tasks+5*failed.long()).ravel()
    out=torch.ones_like(k)
    out[torch.from_numpy(rows)]=0
    return torch.bincount(10*out+k,minlength=20).reshape(2,2,5)


@torch.inference_mode()
def place(st,draw,pool,rows,weight):
    before=unpack(st,draw,pool,rows,weight)
    ix=torch.from_numpy(rows)
    for k,x in pool.entries(st,draw):
        source=pool.bank[k]
        expected=source.flatten(0,1).index_select(0,ix).view(pool.n,32,*source.shape[2:]).transpose(0,1)
        assert expected.dtype==x.dtype and x.shape==expected.shape
        if k=='weights':
            assert torch.equal(expected.double(),before)
            assert torch.equal(torch.from_numpy(weight).reshape(pool.n,32).T,x.cpu())
        else:
            torch._assert_async((x==expected.to(x.device)).all(),'short selection mismatch '+k)
    raw=st.returns-st.values
    assert torch.isfinite(raw).all() and torch.equal(st.advantages,(raw-raw.mean())/(raw.std()+1.e-8))
    return before


class Intake(Whole):
    @torch.no_grad()
    def choose(self,ticks):
        alg,draw,pool=self.alg,self.draw,self.pool
        step=len(self.history)+1
        assert not torch.is_inference_mode_enabled() and ticks==4*T*step and pool.count==3
        assert alg.pool_update==step-1 and self.method=='focus' and T==32 and UNIT in (1,8)
        st=alg.storage
        pool.keep_and_clear(st,draw)
        cover=draw.coverage
        roots=cover.root.clone()
        cpu=torch.get_rng_state()
        gpu=torch.cuda.get_rng_state()
        state=[(p,p._version,p.grad) for m in (alg.actor,alg.critic) for p in m.parameters()]
        b=pool.bank
        adv=(b['returns']-b['values']).squeeze(-1).contiguous()
        q,ids,rows,w,u=choose_rows(b['weights'].numpy(),adv.numpy(),step,self.rank,UNIT)
        groups=counts(b['tasks'],b['failed'],rows)
        idx=positions(rows,step,N)
        before=place(st,draw,pool,rows,w)
        assert all(p._version==v and p.grad is g for p,v,g in state)
        assert torch.equal(cpu,torch.get_rng_state()) and torch.equal(gpu,torch.cuda.get_rng_state())
        assert torch.equal(roots,cover.root) and cover.ticks==ticks
        cover.source_index=idx.to(roots.device)
        assert int(draw.failed.sum())==groups[0,1].sum().item()
        delta=cover.source_index-cover.roots
        assert (delta>=0).all() and (delta<350*N).all() and delta.remainder(N).eq(0).all()
        v=torch.from_numpy(w.reshape(N,32).T.copy())
        stats=dict(step=step,unit=UNIT,offset=u,ids=torch.from_numpy(ids.astype(np.int32)),
                   advantage=adv,groups=groups,weight=float(v.double().sum()),
                   square=float(v.double().square().sum()),maximum=float(v.max()),
                   original=float(before.sum()),avg=pool.avg,sd=pool.sd,mass=pool.mass,
                   qmin=float(q.min()),qmax=float(q.max()),pi_hash=fingerprint([torch.from_numpy(q)]),
                   fixed=fingerprint([v]),index_hash=fingerprint([idx]),adv_hash=fingerprint([adv]))
        if step==1 or self.trial.updates<=36 or step%100==0:
            stats['proof']=fingerprint([b[k] for k in ('actions','actions_log_prob','returns','weights','audit_roots','audit_slots','failed')])
            stats['used']=fingerprint([st.actions,st.actions_log_prob,st.returns,draw.weights,cover.roots,cover.slots,draw.failed])
        self.history.append(stats)
        self.pool=TrainingPool()
        self.pool.round=step
