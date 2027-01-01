"""Read-only variance measurements on rows of a live training batch at a fixed actor."""
import json
import os
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from piece_exact import report

FIELDS=('actor','scale','joint4','failure','advantage')
CHOICES=('row','adv32','mix32','scale10')
MOMENTS=(1,20,40,60,80,100,120,140,160,180,200)


def scaled_score(adv,action,mu,std,param,limits,beta):
    # Use exactly the same score as the actor Gram computation.
    a=adv.detach().reshape(-1,1)
    eps=(action.detach()-mu)/std
    p=param.detach()
    return -(a*(eps.square()-1.)+beta)/std*((p>=limits[0])&(p<=limits[1]))


def scores(v,adv,fail,sigma,width=4096):
    n=len(v)
    assert adv.shape==fail.shape==v.shape==(n,) and n==width*32 and sigma.shape==(n,8)
    def normalize(x,alt):
        return torch.where(x.sum()>0.,x/x.sum().clamp_min(1.e-290),alt)
    one=torch.ones_like(v)/n
    q=normalize(v,one)
    a=adv.double().view(32,width)
    e=normalize((a-a.mean()).square().sum(0),one[:width]*32.)
    f=normalize(fail.double().view(32,width).sum(0),e)
    w=normalize(sigma.double().square().sum(1),q)
    return (q,e,.9*e+.1*f,.9*q+.1*w)


def frequency(table,name,d,n):
    from global_quota import quota,check_optimal
    s=table[CHOICES.index(name)]
    count=quota(s,d)
    check_optimal(s,count)
    assert len(count) in (n,n//32)
    return count.repeat(n//len(count))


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
    assert len(bins)==20 and sum(bins)==n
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
    start=0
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


def assess(drawer,w,value,u):
    if u not in MOMENTS:return
    st=drawer.st
    actor=drawer.alg.actor
    dist=actor.distribution
    device=w.device
    a0=torch.cuda.get_rng_state(device)
    b0=torch.random.get_rng_state()
    seed=drawer.gen.get_state()
    assert w.shape==value.shape and (w==1.).all()
    adv=st.advantages.flatten()
    mu,std=(z.flatten(0,1) for z in st.distribution_params)
    fail=drawer.failed.flatten()
    sigma=scaled_score(adv,st.actions.flatten(0,1),mu,std,dist.std_param,dist.std_range,drawer.alg.entropy_coef)
    table=scores(value,adv,fail,sigma)
    args=[x.double().cpu().numpy() for x in (value,sigma,fail,adv)]
    data=dict(update=u,seed=drawer.seed,fields=FIELDS,failures=int(fail.sum()),
              sigma=std[0].tolist(),average_scale_gradient=sigma.double().mean(0).tolist(),items={})
    for d in (4,8):
        for name in CHOICES:
            c=frequency(table,name,d,len(w))
            g=grams(actor,st,c,sigma)
            data['items'][name+str(d)]=report(c.cpu().numpy(),*args,g,d)
    # Replaying different class batches can change floating-point roundoff.
    allmeans=np.array([z['squared_sum'][0] for z in data['items'].values()])
    assert np.ptp(allmeans)<2.e-4*max(allmeans.max(),1.e-12),allmeans
    assert torch.equal(seed,drawer.gen.get_state()) and torch.equal(a0,torch.cuda.get_rng_state(device))
    assert torch.equal(b0,torch.random.get_rng_state())
    path=Path(os.environ['NIST_TARGET_DIR'])/f'piece-{drawer.seed}-{u}.json'
    with path.open('x') as f:
        json.dump(data,f,allow_nan=False)
    print('PIECE_SCORES',drawer.seed,u,len(w),data['failures'],flush=True)
