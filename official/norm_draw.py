"""Positive iid row proposals for the actual clipped, entropy-regularized policy gradient."""
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

INTERVAL=1
FLOOR=0.1
PILOT=False
AGES=(1,2,4,5,10,20)
FLOORS=(.02,.05,.10,.20)


@torch.inference_mode(False)
@torch.enable_grad()
def block(actor,obs,action,adv,old,entropy,clip):
    records=[]
    def keep(module,inputs,output):
        records.append((module,inputs[0].detach(),output))
    modules=[m for m in actor.modules() if isinstance(m,(nn.Linear,nn.LayerNorm))]
    handles=[m.register_forward_hook(keep) for m in modules]
    try:
        mu=actor(obs)
    finally:
        for h in handles:h.remove()
    assert action.shape==mu.shape and len(records)==len(modules)==len(set(x[0] for x in records))
    dist=actor.distribution
    param=dist.std_param.detach()
    lo,hi=dist.std_range
    std=param.clamp(lo,hi)*.4
    logp=Normal(mu.detach(),std,validate_args=False).log_prob(action).sum(-1)
    ratio=(logp-old.reshape(-1)).exp()
    sign=adv.reshape(-1)
    inactive=((sign>0)&(ratio>1.+clip))|((sign<0)&(ratio<1.-clip))
    mult=torch.where(inactive,0.,sign*ratio)[:,None]
    z=(action-mu.detach())/std
    gm=-(mult*z)/std
    gs=-(mult*(z.square()-1.)+entropy)/std*.4*((param>=lo)&(param<=hi))
    grads=torch.autograd.grad(mu,[r[2] for r in records],grad_outputs=gm)
    known={id(dist.std_param)}
    sq=gs.square().sum(1)
    for (m,x,_),d in zip(records,grads,strict=True):
        assert x.ndim==d.ndim==2 and m.bias is not None and m.weight is not None
        known.update([id(m.bias),id(m.weight)])
        if isinstance(m,nn.Linear):
            sq.add_((x.square().sum(1)+1.)*d.square().sum(1))
        else:
            h=F.layer_norm(x,m.normalized_shape,None,None,m.eps)
            sq.add_(((h.square()+1.)*d.square()).sum(1))
    assert known=={id(p) for p in actor.parameters() if p.requires_grad}
    return sq


def scores(alg,flat,w,chunk=16384):
    names=('observations','actions','advantages','old_actions_log_prob')
    parts=[]
    for i in range(0,len(w),chunk):
        parts.append(block(alg.actor,*(flat[k][i:i+chunk] for k in names),alg.entropy_coef,alg.clip_param))
    return torch.cat(parts).double().sqrt()*w


def proposal(norm,floor=FLOOR):
    assert norm.ndim==1 and norm.dtype==torch.float64 and 0.<floor<1.
    n=len(norm)
    mass=norm.sum()
    p=(1.-floor)*norm/torch.where(mass>0,mass,1.)+floor/n
    cdf=p.cumsum(0)
    cdf=cdf/cdf[-1]
    q=cdf.diff(prepend=cdf.new_zeros(1))
    torch._assert_async((torch.isfinite(q)&(q>=.999*floor/n)).all(),'invalid L2 table')
    return cdf,q


def sample(cdf,q,w,n,k,gen):
    u=torch.rand(k,device=q.device,dtype=torch.float64,generator=gen)
    sel=torch.searchsorted(cdf,u,right=True)
    b=(w[sel]/(n*q[sel])).float()
    torch._assert_async(((b>0)&torch.isfinite(b)).all(),'invalid training weight')
    return sel,b


def replay(norm,step,tables):
    # Subtracting the common mean cancels in both differences. No draws, no counterfactual optimizer.
    n=len(norm)
    v=norm.square()
    row=[n*v.sum(),norm.sum().square()]
    for e in FLOORS:
        qi=proposal(norm,e)[1]
        for interval in AGES:
            key=(e,interval)
            if step%interval==0:
                tables[key]=qi
            prev=tables[key]
            row.extend(((v/prev).sum(),.5*(qi-prev).abs().sum()))
    return torch.stack(row)


def batches(drawer,num_mini_batches,num_epochs):
    s=drawer.st
    n=drawer.weights.numel()
    assert s.training_type=='rl' and drawer.cursor==s.num_transitions_per_env
    assert drawer.loss and (num_mini_batches,num_epochs)==(4,5) and n==4096*32
    size=n//4
    w=drawer.weights.flatten().double()
    torch._assert_async((torch.isfinite(w)&(w>0)).all(),'invalid rollout weights')
    fields=dict(observations=s.observations,actions=s.actions,values=s.values,
                advantages=s.advantages,returns=s.returns,old_actions_log_prob=s.actions_log_prob)
    flat={name:x.flatten(0,1) for name,x in fields.items()}
    params=[x.flatten(0,1) for x in s.distribution_params]
    if not hasattr(drawer,'ledger'):
        drawer.ledger=[]
        drawer.pilots=[]
    audit=PILOT or not drawer.ledger
    ir=drawer.failed.flatten()
    drawn=[]; used=[]; diag=[]; drift=[]; timings=[]; tables={}
    for j in range(20):
        if j%INTERVAL==0 or PILOT:
            if audit:
                torch.cuda.synchronize()
                t=time.perf_counter()
            norm=scores(drawer.alg,flat,w)
            fc,fq=proposal(norm)
            if audit:
                torch.cuda.synchronize()
                timings.append(time.perf_counter()-t)
            if PILOT:
                drift.append(replay(norm,j,tables))
            if j%INTERVAL==0:
                cdf,q=fc,fq
                z=norm.square()
                vv=z.mean()
                second=(z/(n*q)).mean()
                corr=(w/(n*q)).float().double()
                err=(n*q*corr/w-1.).abs().amax()
                torch._assert_async(err<1.e-6,'PPO inverse probability mismatch')
                diag.append(torch.stack((vv,second,norm.mean().square(),q.sum(),n*q.min(),n*q.max(),
                                     (q*corr).sum(),w.mean(),err,(q*ir).sum()*size*min(INTERVAL,20-j))))
        idx,bw=sample(cdf,q,w,n,size,drawer.gen)
        drawn.append(idx);used.append(bw)
        batch=s.Batch(**{name:x[idx] for name,x in flat.items()},
                      old_distribution_params=tuple(x[idx] for x in params))
        batch.loss_weight=bw
        yield batch
    rows=torch.cat(drawn)
    vals=torch.cat(used)
    if drawer.coverage is not None:
        drawer.coverage.consume(drawer.failed,drawer.weights,rows,vals)
    task=drawer.tasks.flatten()[rows]
    fail=ir[rows].long()
    drawer.counts.index_add_(0,task,torch.stack((torch.ones_like(fail),fail),1))
    present=torch.zeros_like(ir)
    present.index_fill_(0,rows,True)
    info=torch.stack(diag)
    drawer.trace.append(torch.stack((ir.sum(),fail.sum(),(present&ir).sum(),info[:,-1].sum())))
    record=torch.cat((info.mean(0),torch.stack((vals.double().mean(),vals.double().square().mean(),
                    info[:,8].amax(),info[:,4].amin(),info[:,5].amax(),present.double().mean()))))
    drawer.ledger.append(record)
    if audit:
        print('NORM143',drawer.seed,len(drawer.ledger),INTERVAL,FLOOR,record.tolist(),sum(timings)/len(timings),flush=True)
    if PILOT:
        drawer.pilots.append((torch.stack(drift).cpu(),timings))
    drawer.cursor=0
    drawer.total+=len(rows)
