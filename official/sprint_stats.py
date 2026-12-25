"""One simultaneous family for the eight post-fork measurements and the previous arms."""
import numpy as np

from rank_sensitivity import draw_by_task

OLD=(('price','plain',8),)
FULL=(('sprint','plain',8),('sprint','price',8),*OLD,('head','plain',4),('duration','plain',4))
METRICS=('mean','slope','shift')


def design(m):
    assert m in (4,8)
    t=np.arange(1,m+1,dtype=float)-(m+1)/2.
    div=t@t
    assert div==(42 if m==8 else 5)
    return np.vstack([np.eye(m),np.ones(m)/m,t/div,np.sign(t)/(m//2)])


def labels(m):
    return [str(73+i) for i in range(m)]+list(METRICS)


def contrast(y, order, pairs):
    assert pairs in (OLD,FULL)
    assert y.shape[-1]==len(order)==len(set(order))
    items=[]
    keys=[]
    for a,b,m in pairs:
        index=lambda arm:[order.index((arm,73+i)) for i in range(m)]
        gap=y[...,index(a)]-y[...,index(b)]
        items.append(gap@design(m).T)
        keys.extend([f'{a}_{b}_{key}' for key in labels(m)])
    assert len(keys)==(47 if pairs==FULL else 11)
    return keys,np.concatenate(items,-1)


def analyze(series,slots,previous=False):
    pairs=OLD if previous else FULL
    order=list(series)
    assert set(order)=={(arm,a) for x,y,n in pairs for arm in (x,y) for a in range(73,73+n)}
    data=np.stack([series[k] for k in order],-1)
    assert data.dtype==np.bool_ and data.shape[:-1]==slots.shape
    points=data.mean((0,1,2))*100.
    keys,theta=contrast(points,order,pairs)
    samples=draw_by_task(data,slots,5000).mean(0)
    other,boot=contrast(samples,order,pairs)
    assert other==keys and np.isfinite(boot).all()
    se=boot.std(0,ddof=1)
    ok=se>1.e-11
    assert ok.any()
    z=np.max(np.abs((boot[:,ok]-theta[ok])/se[ok]),1)
    critical=float(np.quantile(z,.95))
    items={}
    for i,key in enumerate(keys):
        a=float(theta[i])
        h=float(critical*se[i])
        single=np.quantile(boot[:,i],[.025,.975]).tolist() if ok[i] else None
        items[key]=dict(pp=a,se=float(se[i]),single=single,simultaneous=[a-h,a+h] if ok[i] else None)
    flags={}
    for a,b,_ in pairs:
        prefix=a+'_'+b
        passed={}
        for metric in METRICS:
            interval=items[prefix+'_'+metric]['simultaneous']
            passed[metric]=interval[0]>0 if interval else None
        flags[prefix]=dict(passed,accelerating=all(passed.values()) if None not in passed.values() else None)
    return dict(items=items,decisions=flags,draws=5000,seed=7341,family=len(keys),critical=critical,
                undefined=[k for k,f in zip(keys,ok,strict=True) if not f])
