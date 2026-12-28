"""Store repeated starts once. Keep the catalog's joint .5 uniform + .5 risk proposal."""
import json
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch

REPEATS={'mildbag':1,'deepbag':7}
N=262144


def tally(task,n,f,extra):
    """Largest remainders allocated to each task independently."""
    assert extra in REPEATS.values() and task.shape==n.shape==f.shape
    assert all(v.dtype.kind in 'iu' for v in (task,n,f)) and task.ndim==1
    assert np.all((task>=0)&(task<5)&(n>=f)&(f>=0))
    n,f=n.astype(np.float64),f.astype(np.float64)
    d=f*(n-f)/np.maximum(1.,n*(n-1))
    rows=np.ones(len(n),np.int64)
    for t in range(5):
        ids=np.flatnonzero(task==t)
        assert d[ids].sum()>0
        amount=extra*len(ids)
        ideal=amount*d[ids]/d[ids].sum()
        floor=np.floor(ideal).astype(np.int64)
        more=amount-int(floor.sum())
        assert 0<=more<len(ideal)
        order=np.argsort(-(ideal-floor),kind='stable')
        rows[ids]+=floor
        rows[ids[order[:more]]]+=1
        assert rows[ids].sum()==len(ids)+amount
    assert (rows[d==0]==1).all()
    return rows


def probability(task,risk,m):
    assert m.shape==task.shape==risk.shape and task.ndim==1
    assert task.dtype.kind in 'iu' and m.dtype==np.int64 and risk.dtype==np.float64
    assert (m>=1).all() and np.all((task>=0)&(task<5)) and np.all((risk>=0)&(risk<=1))
    n=np.bincount(task,m,minlength=5)
    assert n.min()>0 and n.sum()==m.sum()
    r=m*risk
    assert r.sum()>0
    p=.2*m/n[task]
    q=.5*m/m.sum()+.5*r/r.sum()
    assert np.all(q>=.5*m/m.sum()) and max(abs(p.sum()-1),abs(q.sum()-1))<1.e-12
    np.testing.assert_allclose(np.bincount(task,q*(p/q)),.2,rtol=0,atol=2.e-12)
    return p,q


def signature(x):
    return sha256(np.ascontiguousarray(x,dtype='<i8').tobytes()).hexdigest()


@lru_cache(maxsize=1)
def read_bag():
    from dense_pin import TAG,EXPECTED
    raw=Path(__file__).with_name('starts.json').read_bytes()
    assert sha256(raw).hexdigest()==EXPECTED
    info=json.loads(raw)
    assert info['tag']==TAG and info['extra']==REPEATS[TAG]
    m=np.asarray(info['copies'])
    assert m.dtype==np.int64 and m.shape==(N,) and (m>0).all()
    assert signature(m)==info['array']
    m.setflags(write=False)
    return info,m


def score_table(cells,risk):
    from target_training import fingerprint
    info,m=read_bag()
    assert cells.dtype==torch.long and risk.dtype==torch.float64
    assert cells.shape==risk.shape==(N,) and torch.all((0<=cells)&(cells<35))
    assert signature(cells.numpy())==info['cells']
    tasks=cells.numpy()%5
    assert np.array_equal(np.bincount(tasks,m),np.bincount(tasks)*(1+info['extra']))
    p,q=[torch.from_numpy(x) for x in probability(tasks,risk.numpy(),m)]
    assert float((p/q).max())*4/3<2.8
    if fingerprint([risk])==info['scores']:
        assert fingerprint([p,q])==info['table']
        assert fingerprint([(p/q).float()])==info['ratio']
    return p,q
