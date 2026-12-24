"""Predeclared two-increment and 50-entry families for a nested, single-decision experiment."""
import numpy as np

CAPS=(24,48,96)
METHODS=('raw','linear')
KEYS=('top24','top48','top96','add25_48','add49_96')
TIMES=('32','64','96','128','all')
REPS=10000
SEED=768115


def costs(x):
    # C, V_raw, V_diagonal, three d, three G_raw, three G_diagonal
    assert x.shape[-1]==12 and np.isfinite(x).all()
    c=x[...,:1,None]
    v=x[...,1:3,None]
    d=x[...,None,3:6]
    g=x[...,6:].reshape(*x.shape[:-1],2,3)
    assert (c>0).all() and (d>=0).all() and (np.diff(d,axis=-1)>=-1.e-12).all()
    num=d*v-(c+d)*g
    # Check the two adjacent changes by using the preceding arm as the starting point.
    added=np.diff(num,axis=-1)
    direct=(v-g[...,:2])*np.diff(d,axis=-1)-(c+d[...,1:])*np.diff(g,axis=-1)
    np.testing.assert_allclose(added,direct,rtol=2.e-10,atol=1.e-10)
    return c*v,np.concatenate((num,added),axis=-1)


def draw(a,reps=REPS,seed=SEED):
    assert a.shape==(2,4,32,12)
    rng=np.random.default_rng(seed)
    avg=a.mean((0,2))
    avg=np.vstack((avg,avg.mean(0)))
    rx=[]
    for j in range(0,reps,200):
        loc=rng.integers(0,32,(min(200,reps-j),2,4,32))
        z=a[np.arange(2)[None,:,None,None],np.arange(4)[None,None,:,None],loc]
        y=z.mean((1,3))
        rx.append(np.concatenate((y,y.mean(1,keepdims=True)),1))
    return avg,np.concatenate(rx)


def joint(p,b):
    assert b.shape[1:]==p.shape and np.isfinite(p).all() and np.isfinite(b).all()
    sd=b.std(axis=0,ddof=1)
    inactive=np.ptp(b,axis=0)==0
    assert (sd[~inactive]>0).all()
    standardized=np.where(inactive,0.,np.abs(b-p)/np.where(inactive,1.,sd))
    mult=float(np.quantile(standardized.reshape(len(b),-1).max(1),.95))
    return np.stack([p-mult*sd,p+mult*sd],-1),mult,inactive


def analyze(a,reps=REPS,seed=SEED):
    x,r=draw(a,reps,seed)
    base,y=costs(x)
    den,z=costs(r)
    bad=int((den<=0).sum())
    stats=dict(averages=x.tolist(),denominator=base.tolist(),difference=y.tolist(),
               bootstrap_invalid=bad,reps=reps,seed=seed)
    if bad or (base<=0).any():
        return dict(**stats,defined=False)
    p=y/base
    b=z/den
    p2,b2=p[-1,0,-2:],b[:,-1,0,-2:]
    assert p.shape==(5,2,5) and p2.shape==(2,)
    primary,m2,zero=joint(p2,b2)
    region,m50,inactive=joint(p,b)
    assert np.array_equal(zero,inactive[-1,0,-2:])
    sd=b.std(0,ddof=1)
    lo,hi=np.quantile(b,[.025,.975],axis=0)
    rows={}
    for j,t in enumerate(TIMES):
        by=rows[t]={}
        for i,name in enumerate(METHODS):
            group=by[name]={}
            for k,key in enumerate(KEYS):
                q=group[key]=dict(value=p[j,i,k],sd=sd[j,i,k],constant=bool(inactive[j,i,k]))
                if not q['constant']:
                    q.update(joint=region[j,i,k].tolist(),single=[lo[j,i,k],hi[j,i,k]])
                    if j==4 and i==0 and k>=3:
                        q.update(primary=primary[k-3].tolist())
    return dict(**stats,defined=True,primary_n=2,secondary_n=50,critical_two=m2,critical_all=m50,rows=rows)
