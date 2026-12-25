"""Stratified paired resampling of two transfer estimates for independent starts."""
import numpy as np
from moment_law import NAMES

PAIRS=((3,0),(0,1),(3,1),(2,0),(3,2),(4,3))
SCALES=('raw','adam')
SEED=762512
FAMILY=12


def components(z,x):
    """Per-start, per-proposal moments, with no self-normalization of the new distribution."""
    slot=z['slot']
    d=z['steps']
    v=z['values']
    assert slot.shape==d.shape==(len(v),) and v.shape[1]==2
    r=x[slot]/x[slot,:1]
    assert np.isfinite(r).all() and r.min()>0 and np.isfinite(v).all() and (d>0).all()
    a=r*d[:,None]
    return np.concatenate([a[...,None],v[:,None,:]/r[...,None]],-1),r


def pack(z,x,count):
    row,r=components(z,x)
    j=z['block']
    assert len(j)==len(r) and min(j)>=0 and max(j)<count
    totals=np.column_stack([np.bincount(j,minlength=count),
                            *[np.bincount(j,weights=s,minlength=count) for s in row.reshape(len(r),-1).T]])
    assert totals.shape==(count,1+3*len(NAMES))
    assert np.isfinite(totals).all() and (totals[:,0]>=0).all()
    return totals


def concentrations(z,x,idx):
    def records(w):
        assert len(w)>0
        return dict(sum=float(w.sum()),abs=float(abs(w).sum()),max=float(abs(w).max()),
                    negative=int((w<0).sum()),n_eff=float(w.sum()**2/(w@w)) if w@w>0 else None)
    row,r=components(z,x)
    out={}
    for i,name in enumerate(NAMES):
        out[name]=dict(mass=float(r[:,i].mean()),effective=float(r[:,i].sum()**2/(r[:,i]@r[:,i])),
                       target=float(np.mean(z['weight']/r[:,i]*r[:,i])),
                       contributions=[records(v) for v in row[:,i,:].T])
    b=idx[z['slot']]
    bins=[]
    for k in range(idx.max()+1):
        sel=b==k
        bins.append(dict(n=int(sel.sum()),unique=int(len(np.unique(z['slot'][sel]))),
                         current=[records(v) for v in row[sel,0,:].T],
                         fitted=[records(v) for v in row[sel,3,:].T]) if sel.any() else dict(n=0))
    return dict(names=out,bins=bins)


def estimates(t):
    assert t.ndim==2 and t.shape[1]==1+len(NAMES)*3
    k=t[:,0,None,None]
    mu=t[:,1:].reshape(len(t),len(NAMES),3)
    good=(k[:,0,0]>0)&np.isfinite(mu).all((1,2))&(mu>0).all((1,2))
    with np.errstate(invalid='ignore',divide='ignore'):
        mu=mu/k
        values=mu[:,:,:1]*mu[:,:,1:]
        diff=np.stack([(values[:,i]-values[:,j])/values[:,0] for i,j in PAIRS],axis=1)
    return mu,values,diff,good&np.isfinite(diff).all((1,2))


def analyze(t,reps=10000,seed=SEED):
    assert len(t)==288 and reps>1
    mu,v,p,ok=estimates(t.sum(0,keepdims=True))
    if not ok.all():
        return dict(valid=False,passed=False,reason='nonpositive input')
    p=p[0]
    rng=np.random.default_rng(seed)
    out=np.zeros((reps,t.shape[-1]))
    for x in np.split(t,3,axis=0):
        weights=rng.multinomial(len(x),np.ones(len(x))/len(x),size=reps)
        out+=weights@x
    _,_,boot,valid=estimates(out)
    start=dict(draws=reps,seed=seed,invalid=int((~valid).sum()),family=FAMILY,
               means=mu[0].tolist(),objective=v[0].tolist())
    if not valid.all():
        return dict(start,valid=False,passed=False,reason='invalid resample')
    sd=boot.std(0,ddof=1)
    if np.min(sd)<=1.e-12:
        return dict(start,valid=False,passed=False,reason='degenerate resample')
    assert sd.size==FAMILY
    z=np.abs((boot-p)/sd).max((1,2))
    q=float(np.quantile(z,.95))
    intervals=np.stack([p-q*sd,p+q*sd],axis=2)
    diffs={}
    for i,(s,b) in enumerate(PAIRS):
        key=NAMES[s]+'_minus_'+NAMES[b]
        diffs[key]={col:dict(relative=float(p[i,j]),sd=float(sd[i,j]),joint=intervals[i,j].tolist())
                    for j,col in enumerate(SCALES)}
    return dict(start,valid=True,critical=q,differences=diffs,
                passed=bool(intervals[0,0,1]<0 and intervals[0,1,0]<=0))
