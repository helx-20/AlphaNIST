"""Verify the centered-mass certificate by explicit centering and a sharp example."""
import numpy as np
from global_mass import cap, certificate


def verify(x,keep,r):
    assert x.shape[:2]==keep.shape and keep.mean(1).max()<=cap(r)
    centered=x-x.mean(1,keepdims=True)
    y=np.square(centered).sum(-1)
    e=np.square(x).sum(-1)
    a=certificate(e[keep].sum()/e.sum(),r)
    b=y[keep].sum()/y.sum()
    assert a<=b+1.e-12
    return a,b


def test():
    gen=np.random.default_rng(1300218)
    for r in [2,4]:
        m=38
        q=int(m*cap(r))
        assert m+19*q==m*20//(2*r)
        for i in range(300):
            x=gen.normal(size=(8,m,3))+gen.normal(size=(8,1,3))
            ix=np.arange(m)[None,:]<gen.integers(0,q+1,size=(8,1))
            x[ix]*=gen.uniform(.2,10.)
            verify(x,ix,r)
        # A single spike pattern with all other rows zero saturates e-p.
        y=np.zeros((1,m,1))
        y[:,:q]=1.
        a,b=verify(y,y[...,0]==1,r)
        assert a==1-cap(r) and abs(a-b)<1.e-14
    print('OK 600 random, 2 tight cases')


if __name__=='__main__':
    test()
