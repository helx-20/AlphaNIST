"""Absolute slope contrasts. No division by the estimated slope of the reference."""
import numpy as np
from fixed_stats import SEED,REPS,SIZES,grouped,draw,family
from proposal_cross_stats import intervals
from replica_metric import check_slots

AGES=tuple(range(73,81))
FACTORS=(1.,1.05,1.25,2.)
TABLES=('dynamic','fixed')
LEVELS=('base','split')+tuple(f'd{round(100*k)}' for k in FACTORS)
KEYS=tuple(f'{t}_{n}' for t in TABLES for n in LEVELS)


def slopes(points,omit=None):
    x=np.asarray(points,dtype=np.float64)
    assert x.shape[-2:]==(8,4) and np.isfinite(x).all()
    a=np.array(AGES,dtype=float)
    if omit is not None:
        assert omit in AGES
        x=x[...,a!=omit,:]
        a=a[a!=omit]
    a=a-a.mean()
    # Center the coordinates at their actual times even when an interior point is removed.
    w=a/(a@a)
    v=np.einsum('i,...ij->...j',w,x-x.mean(-2,keepdims=True))
    y=[]
    for j in (0,2):
        p,s=v[...,j],v[...,j+1]
        y.extend((p,s))
        y.extend(s-k*p for k in FACTORS)
    return np.stack(y,-1)


def contrasts(points,boot):
    assert points.shape==(8,4) and boot.ndim==3 and len(boot)>1
    v,y=slopes(points),slopes(boot)
    loo=np.stack([slopes(points,j) for j in AGES])
    se=y.std(axis=0,ddof=1)
    valid=se>1.e-11
    c=None
    if valid.any():
        c=float(np.quantile((np.abs(y[:,valid]-v[valid])/se[valid]).max(axis=1),.95))
    rows={}
    for j,name in enumerate(KEYS):
        h=float(c*se[j]) if valid[j] else None
        delta=float(v[j])
        rows[name]=dict(pp=delta,se=float(se[j]),half=h,
                        joint=[delta-h,delta+h] if h is not None else None,
                        omit=loo[:,j].tolist())
    return dict(family=len(rows),defined=int(valid.sum()),critical=c,rows=rows)


def measure(x,slots):
    check_slots(slots)
    assert x.shape==(5,5,4096,8,4) and x.dtype==np.bool_
    n=x.sum(axis=(0,1,2))
    pp=n/1024.
    rng=np.random.default_rng(SEED)
    boot=np.zeros((REPS,8,4))
    for j,size in enumerate(SIZES):
        m,z=grouped(x[:,j].reshape(5,4096,32),slots[:,j])
        assert m.sum()==20480 and len(m)==size and m.max()<=12
        boot+=draw(m,z,rng,REPS).reshape(REPS,8,4)
    boot*=20.
    ctl=family(pp[:,3]-pp[:,2],boot[:,:,3]-boot[:,:,2])
    out=contrasts(pp,boot)
    for key in ('pp','se'):
        assert abs(out['rows']['fixed_d100'][key]-ctl['rows']['slope'][key])<1.e-11
    cross=intervals(pp,boot)
    return dict(seed=SEED,reps=REPS,clusters=list(SIZES),counts=n.tolist(),ages=list(AGES),
                factors=list(FACTORS),**out),ctl,cross
