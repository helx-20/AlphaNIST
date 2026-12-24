"""Check fixed quotas, ties, zero survivors, metric and card-level accounting."""
import numpy as np
import torch
from cycle_expand import select,columns,CAPS,FULL,REF,transformed,linear_view,POLICY
from cycle_rule import centered


def test_rank():
    torch.manual_seed(76453)
    order=torch.randperm(FULL)
    origin=torch.ones(FULL)
    p=torch.ones((FULL,2),dtype=torch.double)
    score=columns(origin,p)
    assert (score==.125).all()
    est=torch.rand(FULL,dtype=torch.double)+1
    for n in [0,1,23,24,25,48,49,63,94,96,97,3570]:
        active=torch.zeros(FULL,dtype=torch.bool)
        active[order[:2*REF+n]]=True
        for z in (score,torch.randint(1,100,(FULL,1)).double()):
            c=select(order,active,z,est)
            pool=order[2*REF:2*REF+n].numpy()
            rank=pool[np.argsort(-z[pool,0].numpy(),kind='stable')]
            assert c.eligible==n
            assert torch.equal(order[REF:REF+len(c.source)],c.destination)
            assert torch.equal(c.estimated,est[c.source])
            for i,k in enumerate(CAPS):
                np.testing.assert_array_equal(c.source[c.use[:,i]],np.sort(rank[:k]))


def test_metric():
    n=53
    s=torch.arange(REF,REF+n)
    d=s+n
    ref=torch.arange(REF)
    y=torch.randn(REF+n*2,13)
    t=torch.randint(1,300,(len(y),))
    a,b=torch.randn(2,13,dtype=torch.double)
    w=torch.rand(len(y))
    f=torch.rand(13,dtype=torch.double)*1.e4
    ans=transformed(y,t,w,a,b,f)
    np.testing.assert_allclose(ans,centered(y.double()*f,t,w,a*f,b*f),rtol=1.e-11)
    q=linear_view(y,ref,s,d,t,w,(a,b),(f,POLICY))
    np.testing.assert_allclose(q['reference'],ans[:REF].sum())
    m=(y[s]-y[d]).double()*f
    np.testing.assert_allclose(q['gains'],centered(m,t[s]-t[d],w[s],a*f,b*f)/4.,rtol=1.e-11)
    assert linear_view(y[:REF],ref,s[:0],d[:0],t,w,(a,b),(f,POLICY))['gains']==[]


if __name__=='__main__':
    test_rank()
    test_metric()
    print('Nested ranks, first-terminal inputs, stable equal scores and linear gradient metric OK')
