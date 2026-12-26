"""Draw whole dual-GPU blocks, synchronizing widths, outcomes and pairings."""
from pathlib import Path
import json
import sys
import numpy as np

MODES=('learned','risk','random','middle')
WIDTHS=(0,1,4,8)


def interval(keys,observed,reps):
    assert observed.shape==(len(keys),) and reps.shape==(10000,len(keys))
    scale=reps.std(0,ddof=1)
    assert np.isfinite(reps).all() and np.isfinite(observed).all()
    ok=scale>1e-13
    if ok.any():
        z=np.abs(reps[:,ok]-observed[ok])/scale[ok]
        crit=float(np.quantile(z.max(1),.95))
    else:
        crit=0.
    rows={}
    for k,d,v,use in zip(keys,observed,scale,ok,strict=True):
        rows[k]=dict(point=float(d),se=float(v),interval=[float(d-crit*v),float(d+crit*v)] if use else None)
    return dict(n=len(keys),critical=crit,comparisons=rows)


def ratios(x):
    # Leading dimensions are retained. Width 0 is the common negative control.
    n=x[...,0]
    flip=x[...,1]/n
    var=.5*(x[...,2]-x[...,3])/n
    value=np.stack((flip,var),-1)
    return value[...,1:,:]-value[...,:1,:]


def probe(data):
    assert data['kind']=='probe'
    rng=np.random.default_rng(8531)
    mats=[]
    jobs=[]
    rows={}
    keys=[]
    for mode in MODES:
        b=[x for x in data['blocks'] if x['mode']==mode]
        assert len(b)==96
        assert [q['index'] for q in b]==list(range(30100+MODES.index(mode),30484,4))
        x=np.array([q['sums'] for q in b])
        assert x.shape==(96,4,5,13)
        assert (x[:,:,:,0].sum((1,2))==[sum(t[2] for t in q['raw']) for q in b]).all()
        assert (x[...,1]==x[...,7]+x[...,8]).all()
        assert (x[...,4]==x[...,10]+x[...,11]).all()
        assert (x[...,4]==x[...,8]+x[...,9]).all()
        each=x.sum(2)
        total=each.sum(0)
        rows[mode]=dict(total=total.tolist(),task=x.sum(0).tolist())
        d=ratios(total)
        keys.extend(f'{mode}_{w}_{k}' for w in WIDTHS[1:] for k in ['flip','explained'])
        freq=rng.multinomial(96,np.ones(96)/96,size=10000)
        samples=(freq@each.reshape(96,-1)).reshape(10000,4,13)
        mats.append(d.ravel())
        jobs.append(ratios(samples).reshape(10000,-1))
    return dict(seed=8531,fields=data['fields'],groups=rows,**interval(keys,np.concatenate(mats),np.hstack(jobs)))


def estimate(t):
    n,xy,xx=t[...,0],t[...,1],t[...,2]
    assert (n>0).all()
    return np.stack([xy/n,(xx-2*xy)/n],axis=-1)


def boot(data):
    assert data['kind']=='boot'
    assert [r['index'] for r in data['blocks']]==list(range(31000,31096))
    assert all(r['mode']=='middle' for r in data['blocks'])
    x=np.array([r['sums'] for r in data['blocks']])
    assert x.shape==(96,2,4,3,11)
    assert (x[:,:,:,:,0].sum((2,3))==np.array([sum(t[2] for t in q['raw']) for q in data['blocks']])[:,None]).all()
    assert np.array_equal(x[...,0],x[...,4]+x[...,5]+x[...,6])
    assert np.array_equal(x[...,3],x[...,8])
    assert np.array_equal(x[:,:,:,2,1],x[:,:,:,2,3])
    # Counts at each remaining length and number of resolved endings are also kept.
    sums=x.sum(2)
    cases=np.stack((sums[:,:,:2].sum(2),sums[:,:,0]),axis=2)
    rng=np.random.default_rng(8540)
    freq=rng.multinomial(96,np.ones(96)/96,size=10000)
    means=estimate(cases.sum(0))
    draws=estimate((freq@cases.reshape(96,-1)).reshape(10000,2,2,11))
    keys=[f'{pair}_{subset}_{k}' for pair in ('AB','AC') for subset in ('any_open','both_open')
          for k in ('cross','error_delta')]
    return dict(seed=8540,fields=data['fields'],by_remaining=x.sum(0).tolist(),
                subsets=cases.sum(0).tolist(),**interval(keys,means.ravel(),draws.reshape(10000,-1)))


def read(path):
    from hashlib import sha256
    buf=path.read_bytes()
    parsed=json.loads(buf)
    assert len({row['index'] for row in parsed['blocks']})==len(parsed['blocks'])
    return sha256(buf).hexdigest(),parsed


if __name__=='__main__':
    name=sys.argv[1]
    assert name in ('boot','probe')
    sha,data=read(Path(f'{name}Samples85.json'))
    stats=probe(data) if name=='probe' else boot(data)
    print(json.dumps(dict(source=sha,actor=data['actor'],table=data['table'],**stats),
                     ensure_ascii=False,indent=2,allow_nan=False))
