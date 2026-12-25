"""One draw per task, with distinct identities across banks and a realized denominator per task."""
import numpy as np
from sprint_stats import design,labels
from replica_metric import check_slots

SIZES=(7474,7234,7457,7714,7651)
SEED=8025129
REPS=5000


def grouped(gap,slots):
    assert gap.shape[:-1]==slots.shape and slots.ndim==2 and slots.dtype.kind in 'iu'
    assert slots.min()>=0 and slots.max()<8192 and np.isin(gap,[-1,0,1]).all()
    key=slots.astype(np.int64)+8192*np.arange(len(slots))[:,None]
    unique,idx=np.unique(key.flatten(),return_inverse=True)
    n=np.bincount(idx)
    sums=np.stack([np.bincount(idx,weights=y.flatten()) for y in np.moveaxis(gap,-1,0)],axis=1)
    assert len(unique)==len(n) and n.min()>=1 and n.sum()==slots.size
    assert np.array_equal(sums.sum(0),gap.sum((0,1)))
    return n,sums


def draw(n,sums,rng,reps):
    out=[]
    for i in range(0,reps,64):
        pick=rng.integers(0,len(n),size=(min(64,reps-i),len(n)))
        counts=np.stack([np.bincount(row,minlength=len(n)) for row in pick]).astype(np.float64)
        denom=counts@n
        assert np.array_equal(denom,n[pick].sum(1))
        out.append((counts@sums)/denom[:,None])
    return np.concatenate(out,axis=0)


def family(points,samples):
    a=design(8)
    values=points@a.T
    y=samples@a.T
    assert y.ndim==2 and y.shape[1]==11 and np.isfinite(y).all() and np.isfinite(values).all()
    sd=y.std(0,ddof=1)
    ok=sd>1.e-11
    crit=None
    if ok.any():
        z=np.abs((y[:,ok]-values[ok])/sd[ok]).max(1)
        crit=float(np.quantile(z,.95))
    rows={}
    for k,x,s,valid in zip(labels(8),values,sd,ok,strict=True):
        h=s*crit if valid else None
        rows[k]=dict(pp=float(x),se=float(s),joint=[float(x-h),float(x+h)] if valid else None)
    lo={k:None if rows[k]['joint'] is None else rows[k]['joint'][0]>0 for k in ('mean','slope','shift')}
    return dict(family=11,defined=int(ok.sum()),critical=crit,rows=rows,
                average=lo['mean'],acceleration=all(lo.values()) if None not in lo.values() else None)


def analyze(x,slots):
    check_slots(slots)
    assert x.shape==(5,5,4096,8)
    r=np.random.default_rng(SEED)
    y=np.zeros((REPS,8))
    for task,size in enumerate(SIZES):
        n,s=grouped(x[:,task],slots[:,task])
        assert n.max()<=12 and n.sum()==20480 and len(n)==size
        y+=draw(n,s,r,REPS)
    return dict(seed=SEED,reps=REPS,clusters=list(SIZES),
                **family(x.mean((0,1,2))*100.,y*20.))
