"""One simultaneous family across both metrics. A row is always a complete two-card block."""
import numpy as np
from stream_evidence import METRICS,vector
from variance_order import NAMES,CLOCK,LIMIT

SEED=94261228
PAIRS=((0,-1),(0,1),(1,-1),(2,-1),(0,2),(1,2))
KEYS=tuple(NAMES[i]+'_minus_'+('none' if j<0 else NAMES[j]) for i,j in PAIRS)


def resample(data,seed,reps):
    assert data.ndim==3 and data.shape[1]==96 and np.isfinite(data).all()
    rng=np.random.default_rng(seed)
    all_totals=[data.sum((0,1))[None,:]]
    for index in range(0,reps,250):
        count=min(250,reps-index)
        weights=rng.multinomial(96,np.full(96,1./96.),size=(count,len(data)))
        all_totals.append(np.einsum('bki,kij->bj',weights.astype(float),data,optimize=True))
    return np.concatenate(all_totals)


def simultaneous(values,keys,seed):
    assert values.shape[1:]==(2,len(keys)) and len(set(keys))==len(keys)
    assert np.isfinite(values).all()
    v=values[0]
    se=values[1:].std(axis=0,ddof=1)
    assert (se>1.e-14).all() and np.isfinite(se).all(),se
    maxima=np.abs((values[1:]-v)/se).max(axis=(1,2))
    critical=float(np.quantile(maxima,.95))
    scales={}
    for k,m in enumerate(METRICS):
        scales[m]={name:dict(value=float(x),se=float(s),lower=float(x-critical*s),upper=float(x+critical*s))
                   for name,x,s in zip(keys,v[k],se[k],strict=True)}
    return dict(reps=len(values)-1,seed=seed,family=int(v.size),critical=critical,scales=scales)


def normalize(x):
    assert x.shape[-1]==14 and np.isfinite(x).all()
    assert (x[...,0]>0).all() and (x[...,4]>0).all()
    return np.concatenate((x[...,1:4]/x[...,:1],x[...,5:]/x[...,4:5]),axis=-1)


def ratios(y):
    assert y.shape[-1]==12 and np.isfinite(y).all()
    a=y[...,3:].reshape(*y.shape[:-1],3,3)
    assert (y[...,:3]>0).all() and (a[...,0]>=0).all()
    cost=a[...,0]/y[...,0:1]
    gross=a[...,1:].swapaxes(-1,-2)/y[...,1:3,None]
    net=cost[...,None,:]-(1.+cost[...,None,:])*gross
    bound=net-(1.+cost[...,None,:])*gross
    return cost,gross,net,bound


def aggregate(rows):
    total=np.stack([vector(r) for r in rows]).sum(0)
    y=normalize(total)
    c,g,r,b=ratios(y)
    n=sum(q['quota'] for q in rows)
    detail=dict(reference=int(total[0]),openings=int(total[4]),quota_bound=int(n),
                possible=LIMIT*len(CLOCK)*len(rows),union=sum(len(q['use']) for q in rows),
                mean=y.tolist(),methods={})
    users=np.concatenate([q['use'] for q in rows]).astype(np.int64)
    detail['overlap']=(users.T@users).tolist()
    for j,name in enumerate(NAMES):
        take=int(users[:,j].sum())
        stats={k:int(sum(q[k][j] for q in rows)) for k in ('ties','short','blocked','eligible')}
        assert take+stats['short']+stats['blocked']==n
        step=sum(q['steps'][q['use'][:,j]].sum(0) for q in rows)
        np.testing.assert_allclose(step.mean(),total[5+3*j],rtol=0.,atol=0.)
        detail['methods'][name]=dict(**stats,selected=take,steps=step.tolist(),
            average_remaining=float(step.mean()/take) if take else None,
            cost=float(c[j]),scales={m:dict(gross=float(g[k,j]),net=float(r[k,j]),
            conditional=float(b[k,j])) for k,m in enumerate(METRICS)})
    return detail


def compare(x):
    y=normalize(x)
    _,_,r,_=ratios(y)
    delta=np.stack([r[...,i]-(r[...,j] if j>=0 else 0.) for i,j in PAIRS],axis=-1)
    np.testing.assert_allclose(delta[...,1],delta[...,4]-delta[...,5],rtol=1.e-10,atol=1.e-14)
    return delta


def inference(x,reps=10000):
    assert x.shape==(3,96,14)
    totals=resample(x,SEED,reps)
    result=simultaneous(compare(totals),KEYS,SEED)
    result['mean']=normalize(totals[0]).tolist()
    result['joint_pass']={k:all(table[name]['upper']<0 for name in KEYS[:2])
                          for k,table in result['scales'].items()}
    return result
