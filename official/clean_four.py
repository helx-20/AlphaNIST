"""One draw per shuffled quartet per minibatch, with fixed-pool Horvitz-Thompson weights."""
import os
import torch
import torch.nn.functional as F
from torch import nn


def probabilities(norm, floor=.05):
    """Minimize sum norm_i^2 / p_i with a positive lower bound."""
    assert norm.ndim==2 and norm.shape[1]==4 and 0<floor<=.25
    v=norm.double()
    torch._assert_async(((v>=0)&torch.isfinite(v)).all(),'invalid row norms')
    v=torch.where(v.amax(1,keepdim=True)>0,v,torch.ones_like(v))
    v=v/v.amax(1,keepdim=True)
    free=torch.ones_like(v,dtype=torch.bool)
    for _ in range(4):
        u=free*v
        p=u*((1.-floor*(~free).sum(1,keepdim=True).double())/u.sum(1,keepdim=True))
        free=free&(p>=floor)
    p=p.clamp_min(floor)
    torch._assert_async(((p.sum(1)-1.).abs()<2.e-12).all(),'invalid quartet')
    return p


def draw(p,gen):
    """Systematic four points with independent offsets and random cyclic origin per group."""
    n=len(p)
    u=torch.rand((n,1),device=p.device,dtype=torch.float64,generator=gen)
    j=torch.randint(4,(n,1),device=p.device,generator=gen)
    grid=(u+(j+torch.arange(4,device=p.device))%4)*.25
    cdf=p.cumsum(1)
    cdf[:,-1]=1.
    return torch.searchsorted(cdf,grid,right=True).clamp_max_(3)


def gram(x):
    a=x.detach().reshape(-1,4,x.shape[-1]).double()
    return a@a.transpose(1,2)


def block(actor,obs,action,adv,mean,std,entropy):
    """Per-row Gaussian actor gradient Gram at collection, including LayerNorm and learned std."""
    records=[]
    def keep(layer,inp,out):
        records.append((layer,inp[0].detach(),out))
    modules=[m for m in actor.modules() if isinstance(m,(nn.Linear,nn.LayerNorm))]
    handles=[m.register_forward_hook(keep) for m in modules]
    try:
        mu=actor(obs)
    finally:
        for h in handles:h.remove()
    assert mu.shape==mean.shape==std.shape==action.shape and len(records)==len(modules)
    dist=actor.distribution
    param=dist.std_param.detach()
    lo,hi=dist.std_range
    torch._assert_async(((param.clamp(lo,hi)==std)&(std>0)).all(),'actor std mismatch')
    torch._assert_async(((mu.detach()-mean).abs()<.001).all(),'actor mean mismatch')
    adv=adv.detach().reshape(-1,1)
    eps=(action.detach()-mean)/std
    gm=-(adv*eps)/std
    gs=-(adv*(eps.square()-1.)+entropy)/std*((param>=lo)&(param<=hi))
    grads=torch.autograd.grad(mu,[x[2] for x in records],grad_outputs=gm,create_graph=False)
    assert len({id(x[0]) for x in records})==len(modules)
    known={id(dist.std_param)}
    q=gram(gs)
    for (m,a,_),d in zip(records,grads,strict=True):
        assert a.ndim==d.ndim==2 and m.bias is not None and m.weight is not None
        known.update([id(m.bias),id(m.weight)])
        if isinstance(m,nn.Linear):
            q.add_((gram(a)+1.)*gram(d))
        else:
            h=F.layer_norm(a,m.normalized_shape,None,None,m.eps)
            q.add_(gram(h*d)+gram(d))
    assert known=={id(p) for p in actor.parameters() if p.requires_grad}
    return q


@torch.inference_mode(False)
@torch.enable_grad()
def measure(actor,s,groups,weights,entropy):
    # Do not accumulate optimizer gradients, advance a random stream or alter the distribution.
    obs=s.observations.flatten(0,1)
    actions=s.actions.flatten(0,1)
    mean,std=(x.flatten(0,1) for x in s.distribution_params)
    advantages=s.advantages.flatten()
    parts=[]
    for rows in groups.split(1024):
        ix=rows.flatten()
        parts.append(block(actor,obs[ix],actions[ix],advantages[ix],mean[ix],std[ix],entropy))
    w=weights[groups]
    return torch.cat(parts)*w[:,:,None]*w[:,None,:]


def accounting(q,p,local):
    n=4*len(p)
    v=torch.diagonal(q,dim1=1,dim2=2)
    within=q.sum((1,2))
    original=4*v.sum(1)-within
    proposed=(v/p).sum(1)-within
    torch._assert_async((proposed<=original+1.e-8*v.sum(1)+1.e-15).all(),'proposal worsens conditional variance')
    hits=torch.zeros_like(p).scatter_add_(1,local,torch.ones_like(p))
    # Actual squared full-pool perturbation per group. Sum is unbiased for its conditional variance.
    delta=hits/(4*p)-1.
    full=(delta[:,:,None]*delta[:,None,:]*q).sum()
    return torch.stack((original.sum()/n**2,proposed.sum()/n**2,full/n**2,
                        (hits>0).sum(),(hits>1).sum(),p.min(),p.max(),v.sum()))


def resample(drawer,order,w):
    s=drawer.st
    method=os.environ['CLEAN_METHOD']
    assert method in ('base','rows','risk','both','root','turn')
    use=method in ('rows','both','turn')
    idx=order
    epoch=len(getattr(drawer,'ledger',[]))
    if epoch==0:
        drawer.ledger=[]
    if use or epoch==0 or (epoch+1)%100==0:
        g=order.reshape(4,-1).T.contiguous()
        q=measure(drawer.alg.actor,s,g,w,drawer.alg.entropy_coef)
        v=torch.diagonal(q,dim1=1,dim2=2).clamp_min(0).sqrt()
        p=probabilities(v)
        local=draw(p,drawer.gen)
        summary=accounting(q,p,local)
        if use:
            idx=g.gather(1,local).T.contiguous().flatten()
            adjust=torch.empty_like(w)
            adjust[g]=p*4
            w=w/adjust
        if epoch==0 or (epoch+1)%50==0:
            print('CLEAN_FOUR',drawer.seed,epoch+1,method,summary.tolist(),flush=True)
        drawer.ledger.append(summary)
    else:
        drawer.ledger.append(None)
    return idx,w
