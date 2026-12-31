"""Paired changes in selection yield, accounting for per-stratum normalization and slot repeats."""
import numpy as np

ARMS=('half_any','half_run')
TYPES=('failure','contact')
METRICS=('draw','steps','variance')
KEYS=[k+'_'+v+'_'+m for k in ARMS for v in TYPES for m in METRICS]


def terms(score,f,t,block):
    # Each stratum has a fixed equal share. Include the score denominator's derivative.
    n=len(t)
    counts=np.bincount(block)
    assert np.all(counts==counts[0]) and counts.min()>1
    def avg(y):
        return (np.bincount(block,y)/counts)[block]
    x=score/avg(score)
    assert np.all(x>=0) and np.isfinite(x).all()
    a=(1.+x)*.5
    def stat(y,da):
        k=(y-avg(y)-.5*(x-1.)*avg(da*x))/n
        assert abs(k.sum())<1.e-8
        return y.mean(),k
    p,dp=stat(f,np.zeros_like(t))
    c,dc=stat(a*t,t)
    r,dr=stat(a*f,f)
    s,ds=stat(f/a,-f/(a*a))
    v=s-p*p
    assert v>0 and c>0
    return np.array([r,r/c,c*v]),np.column_stack((dr,(dr-r/c*dc)/c,v*dc+c*(ds-2*p*dp)))


def compare(block,score,c):
    vals=[]
    shifts=[]
    t=c['n'].astype(float)
    flags={'failure':(c['y']!=0).astype(float),'contact':c['contact'].astype(float)}
    base={k:terms(score['base'],f,t,block) for k,f in flags.items()}
    for arm in ARMS:
        for tag in TYPES:
            x,dx=base[tag]
            y,dy=terms(score[arm],flags[tag],t,block)
            vals.extend([1.e4*(y[0]-x[0]),1.e6*(y[1]-x[1]),100*(y[2]/x[2]-1.)])
            shifts.extend([1.e4*(dy[:,0]-dx[:,0]),1.e6*(dy[:,1]-dx[:,1]),
                           100*(dy[:,2]-y[2]/x[2]*dx[:,2])/x[2]])
    return np.array(vals),np.column_stack(shifts)


def study(block,score,c,unit,methods,seed,count=10000):
    vals,shifts=compare(block,score,c)
    assert len(vals)==len(KEYS)==12 and np.isfinite(shifts).all()
    for k,x in zip(KEYS,vals,strict=True):
        arm,v,m=k.rsplit('_',2)
        r=methods[arm]['proposal']
        q=methods['base']['proposal']
        a,b=r[v]['drawn'],q[v]['drawn']
        y={'draw':1.e4*(a-b),'steps':1.e6*(a/r['cost']-b/q['cost']),
           'variance':100*(r[v]['ratio']/q[v]['ratio']-1)}[m]
        assert abs(x-y)<1.e-8
    _,inv=np.unique(unit,return_inverse=True)
    d=np.zeros((inv.max()+1,len(vals)))
    np.add.at(d,inv,shifts)
    groups=np.full(len(d),-1,dtype=int)
    groups[inv]=block
    assert np.array_equal(groups[inv],block)
    for k in np.unique(groups):
        assert np.allclose(d[groups==k].sum(0),0.,atol=1.e-7)
    se=np.linalg.norm(d,axis=0)
    valid=se>1.e-10
    rng=np.random.default_rng(seed)
    maxima=[]
    if valid.any():
        delta=d[:,valid]/se[valid]
        for j in range(0,count,96):
            signs=rng.integers(2,size=(min(count-j,96),len(d)),dtype=np.int8)*2-1
            maxima.extend(np.abs(signs@delta).max(1))
    crit=float(np.quantile(maxima,.95,method='higher')) if maxima else 0.
    return dict(critical=crit,seed=seed,units=len(d),count=count,items={
        k:dict(diff=x,se=s,interval=[x-crit*s,x+crit*s],variable=bool(a))
        for k,x,s,a in zip(KEYS,vals,se,valid,strict=True)})
