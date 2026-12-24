"""Paired batch uncertainty for a finite family of frozen actor-gradient rules."""
import numpy as np
from fork_variance import paired_gram

REPS=10000
SEED=850024

def trace_resample(x,w):
    # v* and off-diagonal U* computed from resampling multiplicities.
    n=len(x)
    assert w.shape[1]==n and np.all(w.sum(1)==n)
    diagonal=w@x.diagonal()
    norm2=np.sum((w@x)*w,axis=1)
    cross=(norm2-diagonal)/(n*(n-1))
    var=diagonal/n-cross
    return var,cross


def joint(a,arms,reps=REPS):
    n=len(a)
    assert len(arms)>=1 and n>1 and a.shape==(n,n)
    w=np.random.default_rng(SEED).multinomial(n,[1/n]*n,size=reps).astype(float)
    va,_=trace_resample(a,w)
    rows={}
    joint=[]
    for k,(b,d) in arms.items():
        est=paired_gram(a,b,d)
        vb,_=trace_resample(b,w)
        _,shift=trace_resample(d,w)
        # Bootstrap errors are centered on the empirical population functional.
        # In particular, subtract the squared empirical mean, not its U correction.
        dv=est['candidate']-est['control']
        var_error=(vb-va)-(n-1.)/n*dv
        bias_error=shift-d.mean()
        err=var_error+bias_error
        assert k not in rows and np.isfinite(err).all()
        def basic(point,e):
            return (point-np.percentile(e,[97.5,2.5])).tolist()
        rows[k]=dict(**est,interval=basic(est['delta'],err),
                     variance_interval=basic(dv,var_error),shift_interval=basic(est['shift'],bias_error))
        joint.append(abs(err))
    radius=float(np.percentile(np.maximum.reduce(joint),95))
    for e in rows.values():
        e['simultaneous']=[e['delta']-radius,e['delta']+radius]
        e['relative_pct']=100*e['relative']
    return dict(n=n,seed=SEED,reps=reps,radius=radius,rows=rows)


def signal(g):
    a=g@g.T
    n=len(a)
    s=float((a.sum()-a.trace())/(n*(n-1)))
    v=float(a.trace()/n-s)
    assert v>0
    return dict(norm2=s,variance=v,snr=s/v)
