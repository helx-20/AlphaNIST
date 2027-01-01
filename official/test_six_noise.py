"""Check the formula against autograd, coefficient expectation and a modified archive."""
import torch
import numpy as np
from six_noise import record,verify,OFFSET,BETA
from six_select import probabilities,choose,ARMS,BASE
from pick_select import systematic

torch.manual_seed(973190)
s0=torch.rand(8)*.2+.01
x=torch.zeros(3,6,OFFSET+8,dtype=torch.double)
v=[]
for rank in (0,1):
    n=96
    sd=s0[None,None,:].repeat(n,32,1)
    mu=torch.randn_like(sd)
    a=mu+torch.randn_like(sd)*sd
    ret=torch.rand(n,32,1)**3
    val=torch.rand_like(ret)*.45
    ret[:8]*=8
    w=torch.rand(n,32)*1.6+.3
    p=dict(actions=a,parm_0=mu,parm_1=sd,returns=ret,values=val,weights=w)
    adv=(ret-val).squeeze(2)
    aux=torch.stack([w.double().sum(1),adv.double().sum(1),adv.double().square().sum(1)],1)
    prob,_=probabilities(aux.numpy(),w.amax(1).double().numpy())
    ids,_,_=choose(BASE+rank,rank,prob)
    rows={}
    for k,m in enumerate(ARMS):
        j=ids[m]
        q=torch.from_numpy(prob[m][j])
        c=(w[j].double()*(.25/q[:,None])).float()
        q0=adv[j]
        rows[m]={'gradient':dict(mean=float(q0.mean()),std=float(q0.std()),mass=float(c.double().sum()))}
        std=s0.clone().requires_grad_(True)
        model=torch.distributions.Normal(mu[j],std.expand_as(mu[j]))
        ll=model.log_prob(a[j]).sum(-1)
        ent=model.entropy().sum(-1)
        loss=-((ll*(q0-q0.mean())/(q0.std()+1e-8)+BETA*ent)*c).sum()/c.sum()
        x[0,k,OFFSET:]+=torch.autograd.grad(loss,std)[0].double()/2
    detail=record(p,ids,prob,rows,s0)
    v.append(dict(noise=detail))
    # Integrate over the exact intervals in an independent, fixed order.
    order=np.random.default_rng(71+rank).permutation(n)
    m=adv.double().mean()
    s=adv.double().std()+1e-8
    t=((a.double()-mu.double())/sd.double()).square()-1
    h=(w.double()[:,:,None]*((adv.double()-m)[:,:,None]*t/s+BETA)).sum(1).numpy()
    for k,q in prob.items():
        edges=np.unique(np.r_[0.,np.cumsum(q[order])[:-1]%1,1.])
        estimate=np.zeros(8)
        for left,right in zip(edges[:-1],edges[1:],strict=True):
            if right-left<1.e-12:
                continue
            j=systematic(q,order,(left+right)/2)
            estimate+=(right-left)*np.sum(h[j]/q[j,None],0)/float(w.double().sum())
        np.testing.assert_allclose(estimate,detail['full'],atol=1.e-11)
z=verify(v,x)
assert z['gap']<1.e-6
x[0,2,OFFSET+4]=1.
try:
    verify(v,x)
except AssertionError:
    pass
else:
    raise RuntimeError('modified direction accepted')
print('12 Gaussian backpropagations and all sampling intervals matched, altered direction rejected',z['gap'])
