"""Checks inverse recovery by enumeration, both denominators and shared resampling."""
import numpy as np
import torch
from fork_total import infer,evaluate,pack,transport


def check():
    q=np.array([1.,3.,2.])/6.
    s=np.repeat(np.arange(3),[1,3,2])
    t=np.array([20,40,80])
    base=np.array([[2.,2.],[6.,4.],[8.,20.]])
    v=base[s]/(3*q[s,None])**2
    z,span=transport(dict(slot=torch.from_numpy(s),steps=torch.from_numpy(t[s]),values=torch.from_numpy(v)),q)
    np.testing.assert_allclose(z[:3]/len(s),np.r_[t.mean(),base.mean(0)])
    np.testing.assert_allclose(span,[2./3,2.])
    x=np.array([[6,300,600,1200,20,20,100,40,100,160,200,130,340,380,10,40,50.]])
    u=np.array([[180,480,1600,6,7]])
    a=pack('loan',x,u)
    b=pack('mirror',x[:,:14],u)
    w,i,j,ref=evaluate(a)
    np.testing.assert_allclose(j[0],[[5000,10000],[4845,10098],[5060,10450],[4689.5,10226.5],[4949,9973.75]])
    np.testing.assert_allclose(ref[0],[2400,8000])
    np.testing.assert_allclose(w[0],j[0]/ref[0]-1.)
    np.testing.assert_allclose(evaluate(b)[2][0],j[0,[0,2,1]])
    rng=np.random.default_rng(1)
    a=np.tile(a,(288,1))
    b=np.tile(b,(288,1))
    for m in (a,b):
        m[:,1:4]*=rng.uniform(.96,1.04,(288,3))
    z=infer(a,b)
    assert len(z['items'])==8 and z['critical']>1.96 and z['family']==16
    np.testing.assert_allclose(z['items']['mirror/independent']['value'],evaluate(b.sum(0)[None])[0][0,1])
    try:evaluate(a*np.r_[np.ones(11),500.,np.ones(10)])
    except AssertionError:pass
    else:raise AssertionError('negative remaining variance')
    print('uniform recovery, cost accounting, AC/BC mean, 16 contrasts and invalid denominator OK')


if __name__=='__main__':
    check()
