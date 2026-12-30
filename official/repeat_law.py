"""Features known before a reset. Neither the five evaluation banks nor outcomes at query time."""
import hashlib
import numpy as np


def fingerprint(x):
    return hashlib.sha256(np.ascontiguousarray(x,dtype='<f8').tobytes()).hexdigest()


def law(x):
    y=np.asarray(x,dtype=np.float64)
    assert y.ndim==1 and np.isfinite(y).all() and (y>=.5/y.size).all()
    np.testing.assert_allclose(y.sum(),1.,rtol=0.,atol=1.e-11)
    return y


def proposal(pred):
    """Minimize sum(pred_i/q_i) with a simultaneous floor and normalization."""
    n=len(pred)
    assert pred.ndim==1 and np.isfinite(pred).all() and (pred>0).all()
    b=np.sqrt(pred)
    lo,hi=0.,1./b.sum()
    for _ in range(70):
        c=(lo+hi)/2.
        if np.maximum(.5/n,c*b).sum()>1.:
            hi=c
        else:
            lo=c
    out=law(np.maximum(.5/n,hi*b))
    free=out>.5/n
    assert free.any()
    u=pred/out**2
    np.testing.assert_allclose(u[free],1./hi**2,rtol=2e-12)
    assert np.all(u[~free]<=(1+2e-12)/hi**2)
    return out


def batch(a,k):
    out=tuple(a[f'{k}_{n}'] for n in ('slot','steps','value','batch'))
    i,t,v,b=out
    assert i.shape==t.shape==b.shape and i.ndim==1 and v.shape==(len(i),2)
    assert t.min()>=1 and t.max()<=350 and np.isfinite(v).all()
    assert i.dtype.kind in 'iu' and b.dtype.kind in 'iu' and i.min()>=0
    return out


def moments(i,v,q):
    assert i.max()<len(q) and v.shape==(len(i),2)
    return np.asarray(v,dtype=np.float64)*(q.size*q[i,None])**2


def history(data,q):
    """Three records in. Keep count zero as an explicit nonvisit code."""
    assert len(data)==3
    i,t,v,_=(np.concatenate(a) for a in zip(*data,strict=True))
    n=q.size
    c=np.bincount(i,minlength=n)
    def avg(x):
        return np.bincount(i,weights=x,minlength=n)/np.maximum(c,1)
    t=t.astype(float)
    mean=avg(t)
    sd=np.sqrt(np.maximum(avg(t*t)-mean**2,0.))
    x=np.stack([c,mean,sd],axis=1)
    parts=[]
    for a in moments(i,v,q).T:
        z=np.full(n,-np.inf)
        np.maximum.at(z,i,a)
        z[c==0]=0.
        parts.extend([avg(a),z,avg(np.sqrt(np.maximum(a,0.)))])
    y=np.stack(parts,axis=1)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    assert not x[c==0].any() and not y[c==0].any()
    return x,y


def design(p,q,frame,h):
    """Task indices follow increasing p. Task sizes must be distinct."""
    prob,task,num=np.unique(p,return_inverse=True,return_counts=True)
    assert len(prob)==5
    np.testing.assert_allclose(prob*num,.2,atol=1e-13)
    x,y=h
    assert frame.shape==(len(q),590) and np.isfinite(frame).all()
    raw=np.column_stack((np.eye(5)[task],np.log(q.size*q),frame,x,y)).astype(np.float32)
    assert raw.shape==(q.size,605) and np.isfinite(raw).all()
    return raw


LENGTHS={'R':6,'X':596,'T':599,'G':605}
GRID=(0.,.25,.5,.75,1.)


def choose(prev,cand,validation,q):
    i,_,v,_=validation
    z=[]
    for a in GRID:
        r=law((1-a)*prev+a*cand)
        z.append(float(np.mean(v[:,0]*(q[i]/r[i]))))
    a=GRID[int(np.argmin(z))]
    return law((1-a)*prev+a*cand),dict(grid=GRID,objective=z,alpha=a)
