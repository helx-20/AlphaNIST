"""Conditional splitting, with explicit independent starts and a per-suffix price."""
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import numpy as np

SOURCE='be8124c49c49c63b57bb90647d800ba1c47fc95e0edafd7686354d8456e8034c'
NAMES=('action','risk','net')


def saved(c,r,k):
    """Net variance reduction, relative to unsplit starts at equal expected cost."""
    assert 0<=c<=1 and 0<=r<=1 and k>=1 and math.isfinite(k)
    return 1-(1+(k-1)*c)*(1-r+r/k)


def best(c,r):
    """Real relaxation and best integer on the same list, k=1 always available."""
    assert 0<=c<=1 and 0<=r<=1
    if r<=c:
        return dict(real=1,upper=0,integer=1,achieved=0)
    upper=(math.sqrt(r*(1-c))-math.sqrt(c*(1-r)))**2
    if c==0 or r==1:
        return dict(real=None,upper=upper,integer=None,achieved=None)
    real=math.sqrt((r*(1-c))/(c*(1-r)))
    lo=max(1,math.floor(real))
    k=lo if c*(1-r)*lo*(lo+1)>=r*(1-c) else lo+1
    ans=saved(c,r,k)
    assert k>=1 and -1.e-12<=ans<=upper+1.e-12
    assert abs(saved(c,r,real)-upper)<1.e-12
    return dict(real=real,upper=upper,integer=k,achieved=ans)


def window(c,r):
    """Fractional variance savings at equal expected cost under a fixed list."""
    assert 0<=c<=1 and 0<=r<=1
    return dict(cost=c,share=r,break_even=2*c/(1+c),independent=[saved(c,r,k) for k in (2,3,4)],
                envelope=best(c,r),cap_any=(1+c)*r-c,half_possible=bool(c<.5 and r>.5+math.sqrt(c*(1-c))))


def get_rates(total):
    """Three lists from the same 288 two-GPU pools. Use only raw gradients."""
    z=np.asarray(total,float)
    assert z.shape[-1]==14 and np.all(z[...,[0,1,2,4]]>0)
    start=z[...,1:3]/z[...,0:1]
    items=z[...,5:].reshape(*z.shape[:-1],3,3)[...,:2]/z[...,4,None,None]
    return (items/start[...,None,:])*np.array([1.,2.])


def report(src):
    raw=Path(src).read_bytes()
    assert sha256(raw).hexdigest()==SOURCE
    src=json.loads(raw)
    assert src['arms']==list(NAMES)
    assert [(x['index'],x['rank']) for x in src['records']]==[(i,j) for i in range(52100,52388) for j in (0,1)]
    original=np.array(src['measure'],float).reshape(3,96,14)
    assert np.isfinite(original).all()
    # Same stratified paired resampling as variance_stats.resample.
    rng=np.random.default_rng(94261228)
    rows=[original.sum((0,1))[None,:]]
    for _ in range(40):
        w=rng.multinomial(96,np.full(96,1./96.),size=(250,3))
        rows.append(np.einsum('bki,kij->bj',w.astype(float),original,optimize=True))
    rates=get_rates(np.concatenate(rows))
    center=rates[0]
    sd=rates[1:].std(axis=0,ddof=1)
    assert (sd>0).all() and rates.shape==(10001,3,2)
    t=float(np.quantile(np.abs((rates[1:]-center)/sd).max((1,2)),.95))
    data={}
    for i,name in enumerate(NAMES):
        c,r=map(float,center[i])
        ref=src['detail']['methods'][name]
        assert abs(c-ref['cost'])<1.e-13 and abs(r/2-ref['scales']['raw']['gross'])<1.e-13
        a=window(c,r)
        assert abs(a['independent'][0]+ref['scales']['raw']['net'])<1.e-13
        assert abs(a['cap_any']+ref['scales']['raw']['conditional'])<1.e-13
        low,high=(center[i]+s*t*sd[i] for s in (-1,1))
        assert (low>0).all() and (high<1).all()
        # Net saving is decreasing in cost and increasing in conditional share.
        lo=window(float(high[0]),float(low[1]))
        hi=window(float(low[0]),float(high[1]))
        data[name]=dict(estimate=a,lower_corner=lo,upper_corner=hi)
    return dict(source=SOURCE,seed=94261228,pools=288,reps=10000,critical=t,raw=data,
                toy=window(.2,.36))


if __name__=='__main__':
    print(json.dumps(report(Path(sys.argv[1])/'fv94formal.json'),indent=2,sort_keys=True,allow_nan=False))
