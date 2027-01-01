"""Compute group Gram matrices and the four exact schedule dispersions on the live rollout."""
import json,os
from pathlib import Path
import torch
import numpy as np
from torch import nn
import torch.nn.functional as F
from global_quota import CYCLE,profiles,quota,check_optimal
from strata_order import signals,sorted_order,keys
from strata_dispersion import calculate
from strata_twenty import measure as gram_twenty

CHECKPOINTS=(1,10,20,30,40)
FIELDS=('actor','scale','scale4','mu4','failure','advantage')
METHODS=('base','scale4','both','mu4')

def scaled_score(adv,action,mu,std,param,limits,beta):
    # Use exactly the same score as the actor Gram computation.
    a=adv.detach().reshape(-1,1)
    eps=(action.detach()-mu)/std
    p=param.detach()
    return -(a*(eps.square()-1.)+beta)/std*((p>=limits[0])&(p<=limits[1]))


def aggregate(actor,obs,actions,adv,mean,std,ix,accum):
    # Each row's weight gradient in a linear layer is the outer product of its two factors.
    records=[]
    def hook(module,inputs,out):
        records.append((module,inputs[0].detach(),out))
    modules=[m for m in actor.modules() if isinstance(m,(nn.Linear,nn.LayerNorm))]
    hooks=[m.register_forward_hook(hook) for m in modules]
    try:
        # Match the width used to generate actions. Extra copies have zero upstream derivative.
        width=4096
        assert 0<len(ix)<=width
        pick=ix if len(ix)==width else torch.cat((ix,ix[:1].expand(width-len(ix))))
        mu=actor(obs[pick])[:len(ix)]
    finally:
        for h in hooks:h.remove()
    assert len(modules)==len(records)==len({id(r[0]) for r in records})
    torch._assert_async(((mu.detach()-mean[ix]).abs()<.001).all(),'actor mean mismatch')
    gm=-(adv[ix,None]*(actions[ix]-mean[ix])/std[ix])/std[ix]
    grads=torch.autograd.grad(mu,[x[2] for x in records],grad_outputs=gm,create_graph=False)
    for i,((module,a,_),delta) in enumerate(zip(records,grads,strict=True)):
        a=a[:len(ix)]
        u,v=a.double(),delta[:len(ix)].double()
        if isinstance(module,nn.Linear):
            accum[2*i].addmm_(v.T,u)
        else:
            norm=F.layer_norm(a,module.normalized_shape,None,None,module.eps).double()
            accum[2*i].add_((norm*v).sum(0))
        accum[2*i+1].add_(v.sum(0))


@torch.inference_mode(False)
@torch.enable_grad()
def grams(actor,storage,counts,sigma,chunk=4096):
    # Use double precision for layer outer products and all group sums.
    obs=storage.observations.flatten(0,1)
    action=storage.actions.flatten(0,1)
    mu,std=(x.flatten(0,1) for x in storage.distribution_params)
    adv=storage.advantages.flatten()
    n=len(counts)
    assert n==len(adv) and len(sigma)==n
    device=counts.device
    seq=counts.argsort(stable=True)
    bins=torch.bincount(counts,minlength=21)[1:].cpu().tolist()
    assert len(bins)==20 and sum(bins)<=n
    shapes=[]
    # Establish forward order once; repeated execution of the same module is rejected.
    def remember(m,args,out):
        shapes.extend([m.weight.shape,m.bias.shape])
    modules=[m for m in actor.modules() if isinstance(m,(nn.Linear,nn.LayerNorm))]
    hs=[m.register_forward_hook(remember) for m in modules]
    try:
        with torch.no_grad():actor(obs[seq[:min(chunk,n)]])
    finally:
        for h in hs:h.remove()
    assert len(shapes)==2*len(modules) and sum(x.numel() for x in shapes)+8==sum(p.numel() for p in actor.parameters() if p.requires_grad)
    mats=[torch.zeros((20,*x),device=device,dtype=torch.float64) for x in shapes]
    start=n-sum(bins)
    gs=torch.zeros((20,8),device=device,dtype=torch.float64)
    for j,m in enumerate(bins):
        if m==0:continue
        ids=seq[start:start+m]
        start+=m
        gs[j]=sigma[ids].double().sum(0)
        for ix in ids.split(chunk):
            aggregate(actor,obs,action,adv,mu,std,ix,[a[j] for a in mats])
    gram=gs@gs.T
    for mat in mats:
        t=mat.flatten(1)
        gram.addmm_(t,t.T)
    return gram.cpu().numpy()



def tally(c,vec,energy,gram):
    a=c.cpu().numpy()
    assert a.min()>=0 and a.max()<=20
    def split(x):
        return np.bincount(a,weights=x,minlength=21)[1:]
    def scalar(z):
        sums=np.zeros((21,z.shape[1]),np.float64)
        np.add.at(sums,a,z)
        u=sums[1:]
        return u@u.T
    return np.array([split(v) for v in energy]),np.stack([gram]+[scalar(v) for v in vec])


def disps(actor,st,w,beta,counts,bulk,vec):
    idx=bulk.view(-1,20)
    assert (counts[idx]==counts[idx[:,0:1]]).all()
    q=gram_twenty(actor,st,idx,w,beta)
    h=q.diagonal(dim1=1,dim2=2).sum(1).cpu().numpy()
    a=h-q.sum((1,2)).cpu().numpy()/20
    ix=idx.cpu().numpy()
    def scale(z):
        k=z[ix]
        return np.square(k-k.mean(1,keepdims=True)).sum((1,2))
    c=counts[idx[:,0]].cpu().numpy()
    def group(x):
        return np.bincount(c,weights=x,minlength=21)[1:]
    assert np.all(a>=-1.e-7*h-1.e-20)
    return np.stack([group(a.clip(min=0.))]+[group(scale(z)) for z in vec]),group(h)


def measure(st,actor,w,energy,perm,beta,failed,d):
    sigma,mu=signals(st,actor.distribution,beta)
    mean,std=(z.flatten(0,1) for z in st.distribution_params)
    allsigma=scaled_score(st.advantages.flatten(),st.actions.flatten(0,1),mean,std,
                          actor.distribution.std_param,actor.distribution.std_range,beta)
    assert torch.equal(allsigma[:,3],sigma)
    counts=quota(energy,d)
    check_optimal(energy,counts)
    base,_,tail,mask,_=keys(counts,perm)
    f=torch.bincount(counts,minlength=21)[1:].cpu().numpy()
    assert int(tail.sum())==sum(f%20)
    args=[allsigma,sigma,mu,failed,st.advantages]
    z=[v.detach().reshape(len(w),-1).double().cpu().numpy() for v in args]
    e=[energy.cpu().numpy()]+[np.square(t).sum(1) for t in z]
    parts=[]
    for part in (~mask,mask):
        a=counts*part
        g=grams(actor,st,a,allsigma)
        parts.append(tally(a,z,e,g))
    ene,gram=map(np.stack,zip(*parts))
    residual=[]
    errors=[]
    for primary,secondary in [(sigma,None),(sigma,mu),(mu,None)]:
        order=sorted_order(counts,perm,primary,secondary)
        diff,full=disps(actor,st,w,beta,counts,order[~tail],z)
        err=np.abs(full-ene[0,0]).sum()/max(ene[0,0].sum(),1.e-14)
        assert err<1.e-4,err
        errors.append(float(err))
        residual.append(diff)
    # Compare conditional on the same remainder rows. Offset and permutations are integrated out.
    b=profiles(w.device).cpu().numpy()
    var,border=calculate(f,b,CYCLE,ene,gram,np.stack(residual))
    assert np.all(var>=0) and np.all(var[:,3]<1.e-17)
    assert np.all(var[1,:,2]<=var[0,:,2]*(1+1.e-8)+1.e-17)
    assert np.all(var[3,:,3]<=var[0,:,3]*(1+1.e-8)+1.e-17)
    assert np.all(var<=var[0]*20/19*(1+1.e-4)+1.e-17)
    return counts,dict(variance=var.tolist(),border=border.tolist(),counts=f.tolist(),
                       energy=ene.sum((0,2)).tolist(),error=errors)


def assess(drawer,w,value,perm,u,live,chosen):
    if u not in CHECKPOINTS:return
    st=drawer.st
    actor=drawer.alg.actor
    beta=drawer.alg.entropy_coef
    device=w.device
    cpu=torch.get_rng_state()
    gpu=torch.cuda.get_rng_state(device)
    gen=drawer.gen.get_state()
    assert (w==1.).all() and w.dtype==torch.float64 and len(w)==131072
    out=dict(seed=drawer.seed,update=u,fields=FIELDS,methods=METHODS,values={})
    for d in (4,8,16):
        counts,r=measure(st,actor,w,value,perm,beta,drawer.failed.flatten(),d)
        if d==4:
            scale,mu=signals(st,actor.distribution,beta)
            assert torch.equal(counts,live) and torch.equal(chosen,sorted_order(counts,perm,scale,mu))
        out['values'][d]=r
    assert torch.equal(cpu,torch.get_rng_state()) and torch.equal(gpu,torch.cuda.get_rng_state(device))
    assert torch.equal(gen,drawer.gen.get_state())
    path=Path(os.environ['NIST_TARGET_DIR'])/f'strata-{drawer.seed}-{u}.json'
    with path.open('x') as f:json.dump(out,f,allow_nan=False)
    print('STRATA',drawer.seed,u,len(w),flush=True)
