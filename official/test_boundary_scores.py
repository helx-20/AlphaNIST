"""Disjoint scoring lanes, ties, newly born references, zero tails and late terminations."""
import torch
from types import SimpleNamespace
from unittest.mock import patch
from stream_order import FULL
from boundary_order import BoundaryOrder,EDGE,REFERENCE,CAP
from boundary_scores import BoundaryScores
from stream_scores import totals


def ranks():
    g=torch.Generator().manual_seed(1)
    order=torch.randperm(FULL,generator=g)
    for n in (0,1,127,128,129,300):
        rule=BoundaryOrder(order,24910,1,8,source='new8')
        a=torch.zeros(FULL,dtype=torch.long)
        z=torch.ones(FULL,2,dtype=torch.double)
        chosen=rule.pool[:n]
        a[chosen]=8
        a[rule.pool[n:n+4]]=torch.tensor([7,33,32,8])
        z[rule.pool[n+2:n+4],1]=torch.tensor([0.,-1.],dtype=torch.double)
        p=rule.choose(EDGE,a,z)
        k=min(CAP,n)
        assert rule.diag==dict(positive=n,negative=2,tied=n>CAP)
        assert torch.equal(p.source,chosen[:k])
        assert torch.equal(p.destination,order[REFERENCE:REFERENCE+k])
        assert p.fresh==len(rule.pool)-n-4 and p.membership.shape==(k,1) and p.membership.all()
        assert rule.finish()==k


def fake(actor,st,lanes,coeff,keys,carry,probe,*,full_backward):
    assert full_backward
    for key,c in zip(keys,coeff):
        carry.setdefault(key,torch.zeros(2)).add_(torch.stack((c.sum(),2*c.sum())))


def trajectory():
    # One lane has a birth at 352, then 360, 386, 418. The second lane has
    # no birth until 384. This exercises both sides of the boundary.
    c=(torch.tensor([.1,.25],dtype=torch.double),torch.tensor([.2,-.125],dtype=torch.double))
    s=torch.tensor([2.,.5],dtype=torch.double)
    ratio=torch.tensor([1.,.25,.5,2.])
    a=BoundaryScores(torch.arange(FULL),c,s)
    a.ref=torch.arange(2)
    a.full_backward=True
    for t in (352,384,416):
        u=t+torch.arange(32)
        births=torch.tensor([[352,360,386,418,450],[301,384,419,451,490]])
        active=(births[None,:,:]<=u[:,None,None]).sum(2)-1
        age=torch.zeros(32,FULL,dtype=torch.long)
        done=torch.zeros_like(age,dtype=torch.bool)
        slot=torch.zeros_like(age)
        age[:,:2]=u[:,None]-births[torch.arange(2),active]
        done[:,:2]=births[torch.arange(2),active+1]==u[:,None]+1
        slot[:,:2]=active
        with patch('stream_scores.accumulate',fake):
            a.segment(t,None,SimpleNamespace(dones=done[...,None]),torch.ones_like(age).float(),
                      age,slot,ratio)
    x,_,_=a.result()
    z=a.breakdown()
    k=x['birth'].argsort()
    assert x['birth'][k].tolist()==[352,360,384,386] and x['steps'][k].tolist()==[8,26,35,32]
    assert z['after'][k].tolist()==[0,2,0,0]
    for key,span in ((x['values'],x['steps']),(z['suffix'],z['after'])):
        v=span[:,None].float()*torch.tensor([1.,2.])
        torch.testing.assert_close(key,totals(v,span,x['weight'],c,s),rtol=0,atol=0)
    assert not a.carry and not a.prefix


if __name__=='__main__':
    ranks()
    trajectory()
    print('boundary ranks and suffix checks OK')
