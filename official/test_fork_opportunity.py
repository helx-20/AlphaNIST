"""Enumerate two unequal-weight histories with different lengths and dependent prefix returns."""
import itertools
import numpy as np
from fork_opportunity import pair,rate,aggregate,cross_pair


def test():
    # Two pre-fork histories. Each has three future outcomes. The prefix
    # contribution has a fixed part and one that depends on the future.
    idx=np.array(list(itertools.product(range(2),range(3),range(3))))
    s,a,b=idx.T
    w=np.array([.35,1.65])[s]
    base_len=np.array([2,6])[s]
    pre=np.array([[1.,3.],[-2.,1.]])[s]
    beta=np.array([[.7,.1],[-.2,.4]])[s]
    def draw(h):
        length=np.array([[1,3,2],[2,7,4]])[s,h]
        grad=np.stack((h-s,length*h-2.),1)+beta*(h-1.)[:,None]
        return grad,length
    y,t=draw(a)
    x,u=draw(b)
    Y=(pre+y)*w[:,None]
    L=(base_len+t)*w
    C=(base_len+t).mean()
    center=Y.mean(0)/L.mean()
    v=np.square(Y-L[:,None]*center).sum(1).mean()
    g,d=pair(np.stack((y,x),axis=1),np.stack((t,u),axis=1),w,center)
    centered=[]
    naive=[]
    z1,z2=np.array([.3,-.1]),np.array([-.6,.5])
    for l,r in itertools.product([-1,1],repeat=2):
        left,right=center+l*z1,center+r*z2
        args=np.stack((y,x),1),np.stack((t,u),1),w
        cg,steps=cross_pair(*args,left,right)
        z=(y-x)-(t-u)[:,None]*left
        zprime=(y-x)-(t-u)[:,None]*right
        np.testing.assert_allclose(cg,w*w*(z*zprime).sum(1)/4,atol=1.e-12)
        np.testing.assert_allclose(steps,d)
        centered.append(cg)
        naive.append(pair(*args,left)[0])
    np.testing.assert_allclose(np.mean(centered,axis=0),g,atol=1.e-12)
    assert np.mean(naive)>np.mean(g)
    np.testing.assert_allclose(aggregate([-1.,2.],[2.,3.])['per_step'],.2)
    for use in (s==0,s==1,s>=0):
        z=use*.5
        Y1=Y+((x-y)*(w*z)[:,None])
        L1=L+(u-t)*w*z
        V1=np.square(Y1-L1[:,None]*center).sum(1).mean()
        C1=(base_len+t+use*u).mean()
        G=(g*use).mean()
        D=(d*use).mean()
        np.testing.assert_allclose(Y1.mean(0)/L1.mean(),center)
        np.testing.assert_allclose([v-V1,C1-C],[G,D])
        np.testing.assert_allclose(rate(C,v,D,G),C1*V1/(C*v)-1)
        np.testing.assert_allclose(aggregate(g[use],d[use])['per_step'],G/D)
    np.testing.assert_allclose(rate(60,1,20,.25),0.)
    assert rate(60,1,20,.24)>0 and rate(60,1,20,.26)<0
    assert aggregate([1.,9.],[1.,99.])['per_step']==.1
    print('18 paths, conditional decisions, prefix, random denominator, equal budget and threshold passed')


if __name__=='__main__':
    test()
