"""Independent-pool jackknife for the simultaneous cross-bag comparisons."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np
from balance_stats import split
from balance_cross_gram import FILES,PRIMARY,ACTOR,validate,digest

METRICS=('variance','shift2','mse','signal','along')
EDGES=(('D_P',0,0),('DB_P',0,2),('DB_B',2,2))
SEED=980098
NAMES=('sweep','mini')


def stack(rows):
    return [np.stack([v[k] for v in rows]) for k in ('self','other','within')]


def components(x,y,terms):
    n,m=len(x[0]),len(y[0])
    a,u,h=split(*x)
    b,v,g=split(*y)
    l,r,t=[np.array(terms[k],np.float64) for k in ('left','right','total')]
    assert l.shape==(n,2,3,3) and r.shape==(m,2,3,3) and t.shape==(2,3,3)
    for z in (l,r):
        np.testing.assert_allclose(z.sum(0),t,rtol=1e-11,atol=1e-11)
    cross=np.concatenate([t[None]/(n*m),(t-l)/((n-1)*m),(t-r)/(n*(m-1))])
    # 0 all, 1...n drop one P pool; n+1...n+m drop one D pool. Keep same-bank methods together.
    i=np.r_[np.arange(n+1),np.zeros(m,int)]
    j=np.r_[np.zeros(n+1,int),np.arange(1,m+1)]
    return (a+u)[i],(b+v)[j],h[i],g[j],cross


def contrasts(x,y,terms):
    vx,vy,sx,sy,h=components(x,y,terms)
    out={}
    for i,level in enumerate(NAMES):
        for name,p,d in EDGES:
            den=vx[:,i,p]
            assert den.min()>0 and vy[:,i,d].min()>0
            a=sx[:,i,p,p]
            b=sy[:,i,d,d]
            c=h[:,i,p,d]
            v=vy[:,i,d]-den
            q=a+b-2*c
            for k,r in zip(METRICS,(v,q,v+q,a,c-a),strict=True):
                out[f'{level}_{name}_{k}']=100*r/den
    assert len(out)==30
    return out


def intervals(x,y,t,draws=10000):
    n,m=len(x[0]),len(y[0])
    d=contrasts(x,y,t)
    samples=np.stack(list(d.values()),1)
    assert samples.shape==(1+n+m,30) and np.isfinite(samples).all()
    z=[]
    for batch in (samples[1:n+1],samples[n+1:]):
        a=len(batch)
        z.append((batch.mean(0)-batch)*np.sqrt((a-1)/a))
    influence=np.concatenate(z)
    se=np.linalg.norm(influence,axis=0)
    assert se.min()>0
    gen=np.random.default_rng(SEED)
    maxz=np.abs(gen.standard_normal((draws,n+m))@(influence/se)).max(1)
    crit=float(np.quantile(maxz,.95))
    r={k:dict(point=a,se=b,lo=a-crit*b,hi=a+crit*b) for k,a,b in zip(d,samples[0],se,strict=True)}
    return dict(items=r,n=[n,m],seed=SEED,draws=draws,critical=crit)


def run(root):
    t=root/'crossGram97.json'
    cross=json.loads(t.read_bytes())
    assert cross['actor']==ACTOR and cross['inputs'][FILES[0]]==PRIMARY
    assert {f:digest(root/f) for f in FILES}==cross['inputs']
    raw=[]
    for k,f in enumerate(FILES):
        d=json.loads((root/f).read_bytes())
        validate(d,k)
        raw.append(stack(d['rows']))
    data=intervals(*raw,cross)
    for v,f in zip(raw,('balanceResults97.json','jointResults97.json'),strict=True):
        prior=json.loads((root/f).read_bytes())
        a,b,g=split(*v)
        for i,label in enumerate(NAMES):
            np.testing.assert_allclose(a[0,i]+b[0,i],prior['pieces'][label]['total'],rtol=1e-10,atol=1e-12)
    return dict(**data,inputs={**cross['inputs'],t.name:digest(t)})


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),sort_keys=True,indent=2,allow_nan=False))
