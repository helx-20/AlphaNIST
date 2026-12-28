"""Resolve entry, failure, time-at-risk and per-action incidence without imputing zero hazards."""
import numpy as np


def reach(hist):
    assert hist.ndim==2 and hist.shape[1]==3 and (hist>=0).all()
    r=np.cumsum(hist.sum(1)[::-1])[::-1]
    np.testing.assert_allclose(r-np.r_[r[1:],0],hist.sum(1),atol=r[0]*1e-12,rtol=1e-12)
    return r


def delta(a,b,wa,wb):
    """Difference of safety mass a-b = exposure + incidence + nonoverlap."""
    a,b,wa,wb=map(lambda v:np.asarray(v,dtype=float),(a,b,wa,wb))
    assert a.shape==b.shape==wa.shape==wb.shape
    assert np.all((wa>=0)&(wb>=0)&(a>=0)&(b>=0))
    assert np.all(a<=wa*(1+1e-10)) and np.all(b<=wb*(1+1e-10))
    ok=(wa>0)&(wb>0)
    xa,xb=a[ok]/wa[ok],b[ok]/wb[ok]
    z=np.array([((wa[ok]-wb[ok])*(xa+xb)/2).sum(),((wa[ok]+wb[ok])*(xa-xb)/2).sum(),
                (a[~ok]-b[~ok]).sum()])
    np.testing.assert_allclose(z.sum(),(a-b).sum(),rtol=1e-10,atol=1e-12)
    return z


def split(a,b,start=33,stop=350):
    assert a.shape==b.shape and a.ndim==3 and a.shape[1:]==(350,3)
    assert 1<=start<=stop<=350
    def sides(t):
        return np.stack([reach(h) for h in t])[:,start-1:stop],t[:,start-1:stop,1]
    x,u=sides(a)
    y,v=sides(b)
    joint=delta(u,v,x,y)
    gate=delta(u.sum(1),v.sum(1),x[:,0],y[:,0])
    np.testing.assert_allclose(joint.sum(),gate.sum(),atol=1e-12)
    return dict(net=(u-v).sum(),cross=gate,action=joint,
                arrival=np.array([x[:,0].sum(),y[:,0].sum()]),
                steps=np.array([x.sum(),y.sum()]),fail=np.array([u.sum(),v.sum()]))
