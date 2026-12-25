"""Predeclared paired noise interactions for the three complete 73-80k trajectories."""
from itertools import product
import numpy as np

from rank_sensitivity import draw_by_task
from sprint_stats import design

METHODS=('plain','price','sprint')
AGES=tuple(range(73,81))
PAIRS=(('sprint','plain'),('sprint','price'),('price','plain'))
GROUPS=('overall','rj45')
LEVELS=('native','scaled','interaction')
METRICS=tuple(map(str,AGES))+('first7','mean','slope','shift')
RESULTS=('clean','safety','timeout')
PRIMARY=tuple(f'{g}_sprint_plain_{l}_first7' for g in GROUPS for l in LEVELS[1:])
ORDER=tuple(product(LEVELS[:2],METHODS,AGES))
WEIGHTS=np.vstack([np.eye(8),np.r_[np.ones(7)/7.,0.],design(8)[-3:]])


def contrast(y):
    """Task x condition. The task mean is taken within each replicate."""
    assert y.shape[-2:]==(5,len(ORDER)) and np.isfinite(y).all()
    x=y.reshape(*y.shape[:-1],2,3,8)
    rows={}
    for g,z in zip(GROUPS,(x.mean(-4),x[...,4,:,:,:]),strict=True):
        for left,right in PAIRS:
            d=z[...,METHODS.index(left),:]-z[...,METHODS.index(right),:]
            both=(d[...,0,:],d[...,1,:])
            for l,v in zip(LEVELS,(*both,both[1]-both[0]),strict=True):
                scores=v@WEIGHTS.T
                for i,m in enumerate(METRICS):
                    rows[f'{g}_{left}_{right}_{l}_{m}']=scores[...,i]
    assert len(rows)==216
    return rows


def intervals(points,draws,names):
    assert len(set(names))==len(names)>0 and set(points)==set(draws)
    val=np.array([points[k] for k in names])
    reps=np.stack([draws[k] for k in names],axis=-1)
    assert val.shape==(len(names),) and reps.ndim==2 and len(reps)>=100
    assert np.isfinite(val).all() and np.isfinite(reps).all()
    se=reps.std(0,ddof=1)
    ok=se>1.e-11
    q=None
    if ok.any():
        maxz=np.abs((reps[:,ok]-val[ok])/se[ok]).max(axis=1)
        q=float(np.quantile(maxz,.95))
    out={}
    for k,x,e,good in zip(names,val,se,ok,strict=True):
        h=float(q*e) if good else None
        ci=[float(x-h),float(x+h)] if good else None
        sign='undefined' if not good else 'positive' if ci[0]>0 else 'negative' if ci[1]<0 else 'unresolved'
        out[k]=dict(pp=float(x),se=float(e),joint=ci,direction=sign)
    return dict(family=len(names),critical=q,items=out)


def analyze(raw,slots,reps=5000):
    assert len(raw)==48 and set(raw)==set(ORDER)
    assert slots.shape[:2]==(5,5)
    data=[]
    for out in RESULTS:
        z=np.stack([raw[k][out] for k in ORDER],axis=-1)
        assert z.dtype==np.bool_ and z.shape==slots.shape+(len(ORDER),)
        data.append(z)
    assert (np.add.reduce(data,dtype=np.int8)==1).all()
    counts=np.stack([z.sum((0,2)) for z in data])
    assert counts.shape==(3,5,48) and (counts.sum(0)==5*slots.shape[2]).all()
    d=draw_by_task(data[0],slots,reps).transpose(1,0,2)
    points=contrast(counts[0]*(100./(5*slots.shape[2])))
    draws=contrast(d)
    return dict(seed=7341,draws=reps,order=ORDER,outcomes=RESULTS,counts=counts.tolist(),
                primary=intervals(points,draws,PRIMARY),supplement=intervals(points,draws,list(points)))
