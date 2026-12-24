"""Boundary, clock, tie and malformed-record tests for the frequency diagnostic."""
import numpy as np
from frequency_risk import BLOCK,bins,compare,labels,resolve,schedule,top


def rejected(f,*args):
    try:
        f(*args)
    except AssertionError:
        return
    raise AssertionError('invalid evidence accepted')


def main():
    assert schedule(0)==(0,BLOCK-350)
    assert schedule(1)==(BLOCK+1,2*BLOCK-350)
    assert schedule(4)==(4*BLOCK+1,5*BLOCK-350)
    assert labels(0)==['shared64'] and labels(1)==['one65','shared64']
    assert labels(2)==['one66','one65','two66'] and labels(3)==['one67','one66','two66']
    assert labels(4)==['one68','one67','two68']
    p=np.array([.005,.08,.055,.86])
    q=np.array([.5,.2,.2,.1])
    u=np.full(4,.25)
    k=top(q,p)
    np.testing.assert_allclose(k,[[1,.005/.135,.005/.135,0],[1,.095/.135,.095/.135,0]])
    np.testing.assert_allclose(top(u,p),np.repeat([[.01],[.10]],4,axis=1))
    assert np.array_equal(top(q,p)[:,[3,1,2,0]],top(q[[3,1,2,0]],p[[3,1,2,0]]))
    width=3
    # At tick 1000 the *previous* q is still active. Both long timeouts are followed to their last action.
    raw=np.array([[1,3],[0,0],[2,1],[3001,0],[3003,1],[3005,2],[3004,3],[4053,2]])
    rows=np.array([[3001,3001,0,1,p[0]/q[0],1,0],
                   [3005,3005,2,1,p[2]/u[2],1,0],
                   [4050,3003,1,0,p[1]/u[1],1,1],
                   [5100,4053,2,0,p[2]/u[2],1,1]],dtype=float)
    rows[:,4]=rows[:,4].astype(np.float32)
    args=([1000],np.stack([q,u]),p,1701,width)
    outcomes=resolve(raw,rows,*args)
    span=(1001,1350,raw[:,0]//width,raw[:,1],outcomes,p)
    mass,stats=bins(*span,u)
    assert stats==dict(first=4,after=7,starts=3,failed=2,safety=1,timeout=1)
    np.testing.assert_allclose(mass[1],[0,.32,.22,0])
    rejected(bins,*span,q)
    result=compare(mass,['a','b','c'],{'a':k,'b':top(u,p),'c':k})
    np.testing.assert_allclose(result['delta']['a-c'],[0.,0.])
    np.testing.assert_allclose(result['delta']['a-b'],[.005/.135-.01,.095/.135-.1])
    for i,j,value in [(0,4,p[0]/u[0]),(2,0,4047),(2,2,0),(1,1,3004),(0,3,2),(1,4,.5)]:
        bad=rows.copy()
        bad[i,j]=value
        rejected(resolve,raw,bad,*args)
    rejected(resolve,np.insert(raw,4,raw[4],axis=0),rows,*args)
    print('frequency risk checks passed')


if __name__=='__main__':
    main()
