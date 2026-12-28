"""Enumerate reset and replay choices, with counts and probabilities unequal across instants."""
import numpy as np
from fresh_mass import partition,check_law,offered,classes,sample,table,STAT


def reject(f,*a):
    try:
        f(*a)
    except AssertionError:
        return
    raise AssertionError('accepted altered inputs')


def test():
    n=np.full(6,10)
    f=np.array([0,1,2,2,3,10])
    assert partition(n,f,np.array([1,1,2,4,5,1])).tolist()==list(range(6))
    reject(partition,n,f,np.array([2,1,2,4,5,1]))
    p=np.array([.25,.75])
    q=np.array([[.75,.25],[.25,.75],[.5,.5]])
    ticks=400
    cut=200
    t0=np.array([0,199,200,201,400])
    i=np.array([0,0,1,0,1])
    per=np.array([[2,1],[1,1],[0,0]])
    check_law(t0,i,q,per,[3,5],cut,ticks)
    reject(check_law,t0,i,q,per,[2,5],cut,ticks)
    reject(check_law,t0,i,q,per[::-1],[3,5],cut,ticks)
    reject(check_law,t0,i,q*2,per,[3,5],cut,ticks)
    assert classes(np.array([1,1,1,1,1,0]),np.array([8,9,32,33,350,350])).tolist()==[1,2,2,3,3,4]
    reject(classes,np.array([0]),np.array([349]))
    # The last allowed launch t=50 is retained, the otherwise identical t=51 is not.
    reset=np.array([[0,0],[1,1],[40,1],[41,1],[100,1],[102,1]])
    z=dict(draw=np.array([20,20,50]),slot=np.array([1]),id=np.array([0,0,0]))
    assert offered(reset,z,2,ticks).tolist()==[2,3,4]
    reject(offered,reset,dict(z,draw=np.array([20,50]),id=np.array([0,0])),2,ticks)
    for t,b in [(199,0),(200,0),(201,1)]:
        s=np.array([0,1,1])
        coin=np.array([False,False,True])
        avail=s==1
        w=sample(p,q,np.full(3,t),s,avail,coin,cut)
        prob=q[b,s]*[1,.5,.5]
        np.testing.assert_allclose(prob*w,[.25,.75,0])
        for f0 in range(2):
            for f1 in range(2):
                for replay in range(2):
                    np.testing.assert_allclose(prob@(w*[f0,f1,replay]),.25*f0+.75*f1)
        reject(sample,p,q,np.full(3,t),s,~avail,coin,cut)
    # 1 start with an error and then 3 starts without: per-tick risk 1/2, per-draw risk 1/4.
    x=table(np.array([2]),np.array([3]),np.zeros(4,int),np.array([0,1,1,1]),
            np.array([1,0,0,0]),np.ones(4),np.array([1,3,1]),175+1)
    for j,factor in [(0,4),(1,2)]:
        assert np.isclose(x[j,0,2,3,STAT.index('mass')],factor)
        assert x[j,0,2,3,STAT.index('safety8')]==1
    print('ok, two draw laws, exact clock boundary, replay weighting, timing and duplicate offers')


if __name__=='__main__':
    test()
