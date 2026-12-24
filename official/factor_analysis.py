"""Conditional paired inference across five factorial rules and the unsplit control."""
import numpy as np
from cycle_factor import RULES
from cycle_rule import TIMES

PAIRS={
    'weight_vs_time':(0,-1,1,0,0),
    'joint_vs_gain':(0,0,0,-1,1),
    'gain_vs_time':(0,-1,0,1,0),
    'joint_vs_weight':(0,0,-1,0,1),
    'interaction':(0,1,-1,-1,1),
    'joint_vs_random':(-1,0,0,0,1),
    'time_vs_random':(-1,1,0,0,0),
}
NAMES=RULES+tuple(PAIRS)
KEYS=tuple(str(t) for t in TIMES)+('all',)
SEED=765061
REPS=10000


def estimate(x):
    assert x.shape[-1]==12 and np.isfinite(x).all()
    c,v=x[...,0:1],x[...,1:2]
    d,g=x[...,2:7],x[...,7:12]
    assert (c>0).all() and (d>=0).all()
    change=d*v-(c+d)*g
    terms=np.asarray(list(PAIRS.values()))
    assert terms.shape==(7,5) and not terms.sum(1).any()
    return (c*v)[...,0],np.concatenate((change,change@terms.T),axis=-1)


def paired(x,reps=REPS,seed=SEED):
    assert x.ndim==3 and x.shape[0]==4 and x.shape[-1]==12
    n=x.shape[1]
    assert n>1 and reps>=100
    avg=x.mean(1)
    avg=np.vstack([avg,avg.mean(0)])
    base,point=estimate(avg)
    rng=np.random.default_rng(seed)
    loc=rng.integers(0,n,size=(reps,4,n))
    raw=x[np.arange(4)[None,:,None],loc].mean(2)
    mat=np.concatenate([raw,raw.mean(1,keepdims=True)],1)
    den,sample=estimate(mat)
    meta=dict(averages=avg.tolist(),seed=seed,replicates=reps,per_age=n,
              group=list(RULES),coefficients=PAIRS,family=len(NAMES)*len(KEYS))
    if (base<=0).any() or (den<=0).any():
        return dict(**meta,defined=False,change=point.tolist(),base=base.tolist(),
                    nonpositive=int((den<=0).sum()))
    p=point/base[:,None]
    b=sample/den[...,None]
    se=b.std(axis=0,ddof=1)
    assert b.shape==(reps,5,12)
    fixed=(np.ptp(b,axis=0)==0)|(se==0)
    z=np.where(fixed[None],0.,np.abs(b-p)/np.where(fixed,1.,se))
    multiplier=float(np.percentile(z.max((1,2)),95))
    low,high=np.percentile(b,[2.5,97.5],axis=0)
    result={}
    for i,t in enumerate(KEYS):
        row=result[t]={}
        for j,k in enumerate(NAMES):
            y=float(p[i,j])
            d=float(se[i,j])*multiplier
            v=dict(net=y,raw=float(point[i,j]),constant=bool(fixed[i,j]))
            if not fixed[i,j]:
                v.update(se=float(se[i,j]),single=[float(low[i,j]),float(high[i,j])],joint=[y-d,y+d])
            row[k]=v
    return dict(**meta,defined=True,multiplier=multiplier,comparisons=result)
