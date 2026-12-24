"""Stable membership, boundary costs, and common-prefix GAE."""
import torch
from types import SimpleNamespace
from early_choice import *

torch.set_num_threads(2)
torch.manual_seed(61)
order=torch.randperm(FULL)
alive=torch.ones(FULL,dtype=torch.bool)
p=torch.ones(FULL)*.1
w=torch.ones(FULL)
pred=torch.ones(FULL,2,dtype=torch.double)
pred[:,0]=PRICE*8
pred[:,1]=8
z=columns(w,p,pred)
x=select(order,alive,z,pred[:,1])
assert x.use.sum(0).tolist()==[24,24,0,24,24] and len(x.source)==24
assert torch.equal(x.source,order[2*REF:2*REF+24].sort().values)
pred[order[2*REF+33],0]+=1
z=columns(w,p,pred)
x=select(order,alive,z,pred[:,1])
assert x.use.sum(0).tolist()==[24,24,1,24,24] and len(x.source)==25
alive.zero_()
assert len(select(order,alive,z,pred[:,1]).source)==0
alive[order[2*REF:2*REF+3]]=True
assert len(select(order,alive,z,pred[:,1]).source)==3
for t in AGES[:-1]:
    src,dst=x.source,x.destination
    new=lambda: torch.randn(32,FULL,1)
    st=SimpleNamespace(dones=torch.zeros(32,FULL,dtype=torch.uint8),step=32,
        values=new(),observations={'policy':new(),'perception':new()},rewards=new(),
        actions=new(),actions_log_prob=new(),distribution_params=(new(),new()))
    st.dones[:t,dst]=1
    old=st.actions.clone()
    copy_history(st,t,src,dst)
    assert not st.dones.any() and torch.equal(st.actions[:t,dst],old[:t,src])
    assert torch.equal(st.actions[t:],old[t:])
    adv=torch.randn(32,FULL)
    delta=torch.randn(t,len(src))
    for i in reversed(range(t)):
        for idx in (src,dst):
            adv[i,idx]=delta[i]+(.995*.9)*adv[i+1,idx]
    assert gae_check(adv,t,src,dst)<1.e-5
    adv[t-1,src[0]]+=.01
    try:
        gae_check(adv,t,src,dst)
    except AssertionError:
        pass
    else:
        raise AssertionError('prefix mismatch missed')
print('pre-action quota, no eligible candidates, prefix copies and shared GAE checked')
