"""Verify native and reweighted moments with unequal probabilities within each cell."""
import numpy as np
from failure_group import pack,Grouped


def check():
    g=np.array([0,0,1,1])
    h=np.array([.1,.2,.3,.4])
    q=np.array([.22,.17,.23,.38])
    p=np.array([.25]*4)
    t=np.array([9,5,23,60])
    f=np.array([True,False,True,True])
    s=np.arange(4)
    v=np.array([[1.,2.],[2.,-1.],[6.,3.],[19.,4.]])
    u=q/h
    w=p/h
    a=pack(g,u,(s,t,w,f),(s,v),2)
    b=pack(np.zeros_like(g),np.ones_like(h),(s,t,w,f),(s,v),1)[0]
    direct=np.zeros((2,8))
    for i in range(4):
        direct[g[i]]+=[1,t[i]*q[i]/h[i],p[i]**2*f[i]/q[i]/h[i],1,
                       v[i,0]*h[i]/q[i],v[i,1]*h[i]/q[i],q[i]*f[i]/h[i],w[i]*f[i]]
    np.testing.assert_allclose(a,direct)
    np.testing.assert_allclose(b,[4,t.sum(),w[f]@w[f],4,*v.sum(0),f.sum(),w[f].sum()])
    assert not np.isclose(b[1],(a[:,1]*np.bincount(g,h)/np.bincount(g,q)).sum())
    pool=np.zeros((3,4))
    energy=np.zeros((3,13))
    pool[1]=[4,t.sum(),w[f].sum(),w[f]@w[f]]
    pool[0]=[1,0,w[1],w[1]**2]
    pool[1,0]=3
    energy[0,[0,11,12]]=[4,*v.sum(0)]
    d=Grouped()
    d.n=2
    d.info=dict(actual='q',base='p')
    d.by_block=[np.vstack((a,b))]
    rows=[dict(pool=pool,counts=energy)]
    d.finish(rows)
    for k in range(8):
        d.by_block[0][-1,k]+=1.
        try:d.finish(rows)
        except AssertionError:pass
        else:raise AssertionError(k)
        d.by_block[0][-1,k]-=1.
    print('Unequal conditional probabilities, native moments, eight corruption guards verified')


if __name__=='__main__':
    check()
