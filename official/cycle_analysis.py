"""Stratified paired contrasts for additional sampled suffixes, conditional on calibration."""
import numpy as np


METHODS=('random','mixture','weighted','duration')
TIMES=(32,64,96,128)
KEYS=METHODS+tuple(k+'_minus_random' for k in METHODS[1:])
NAMES=tuple(str(t) for t in TIMES)+('all',)
SEED=763061
REPS=10000


def estimate(x):
    """x holds C,V,d[4],G[4] as per-start averages. Never divide by a per-group count."""
    assert x.shape[-1]==10 and np.isfinite(x).all()
    c,v=x[...,0:1],x[...,1:2]
    assert (c>0).all() and (x[...,2:6]>=0).all()
    d,g=x[...,2:6],x[...,6:10]
    raw=d*v-(c+d)*g
    return (c*v)[...,0],np.concatenate((raw,raw[...,1:]-raw[...,0:1]),axis=-1)


def paired(x,repeats=REPS,seed=SEED):
    """Equal masses for the four fixed times, resample pairs of workers together."""
    assert x.ndim==3 and x.shape[0]==4 and x.shape[1]>0 and x.shape[2]==10
    n=x.shape[1]
    rng=np.random.default_rng(seed)
    avg=x.mean(1)
    avg=np.vstack([avg,avg.mean(0)])
    base,point=estimate(avg)
    loc=rng.integers(0,n,size=(repeats,4,n))
    bs=x[np.arange(4)[None,:,None],loc].mean(2)
    bs=np.concatenate([bs,bs.mean(1,keepdims=True)],axis=1)
    den,rep=estimate(bs)
    allowed=(base>0).all() and (den>0).all()
    if not allowed:
        return dict(defined=False,averages=avg.tolist(),delta=point.tolist(),
                    problematic=int((den<=0).sum()))
    p=point/base[:,None]
    b=rep/den[...,None]
    deviation=np.abs(b-p)
    assert p.shape==(5,7) and b.shape==(repeats,5,7)
    sd=b.std(axis=0,ddof=1)
    fixed=(np.ptp(b,axis=0)==0)|(sd==0)
    safe=np.where(fixed,1.,sd)
    standardized=np.where(fixed[None],0.,deviation/safe)
    mult=float(np.quantile(standardized.max((1,2)),.95))
    equal=float(np.quantile(deviation.max((1,2)),.95))
    low,high=np.quantile(b,[.025,.975],axis=0)
    result={}
    for t,tag in enumerate(NAMES):
        vals=result[tag]={}
        for m,name in enumerate(KEYS):
            z=float(p[t,m])
            e=float(sd[t,m])
            row=dict(net=z,change=float(point[t,m]),constant=bool(fixed[t,m]))
            if not row['constant']:
                row.update(se=e,single=[low[t,m],high[t,m]],joint=[z-e*mult,z+e*mult],
                           unscaled=[z-equal,z+equal])
            vals[name]=row
    return dict(defined=True,n=n,replicates=repeats,seed=seed,averages=avg.tolist(),
                multiplier=mult,equal=equal,comparisons=result)
