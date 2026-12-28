"""Classified historic disagreement, exact integer quotas and held-forward profiles."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from early_visit import read, RECEIPTS, FIELDS_V, CELL_SHA, COPY_SHA
from dense_bag import N, tally, signature
from dense_exposure import BANK, PARENT

ARMS=['P','M','E','W','EW']
METRICS=['all','first8','next24','after32','timeout','failure']


def scores(h):
    assert h.dtype.kind in 'iu' and h.ndim==2 and h.shape[1]==5 and np.all(h>=0)
    h=h.astype(np.int64)
    n=h[:,0]
    f=h[:,1:].sum(1)
    assert np.all(n>=f)
    d=np.stack((f,*h[:,1:].T),axis=1)*(n-f)[:,None]
    assert np.array_equal(d[:,0],d[:,1:].sum(1))
    return np.column_stack((d/np.maximum(n*(n-1),1)[:,None],f/np.maximum(n,1)))


def quota(d):
    assert d.ndim==1 and np.isfinite(d).all() and np.all(d>=0) and d.sum()>0
    ideal=len(d)*d
    if abs(d.sum()-1)>1.e-12:
        raise AssertionError('not a probability law')
    m=np.floor(ideal).astype(np.int64)
    missing=len(d)-int(m.sum())
    assert 0<=missing<len(d)
    order=np.argsort(-(ideal-m),kind='stable')
    m[order[:missing]]+=1
    assert m.sum()==len(d) and not m[d==0].any() and np.max(abs(m-ideal))<=1.
    return m+1


def make(task,h):
    assert task.shape==(len(h),) and set(task.tolist())==set(range(5))
    out={k:np.ones(len(task),np.int64) for k in ARMS}
    s=scores(h)
    for t in range(5):
        ix=task==t
        both,early=s[ix,:2].T
        x,y=np.sqrt(both),np.sqrt(early)
        assert np.all(early<=both) and early.sum()>0
        for name,a,b in [('E',both,early),('EW',x,y)]:
            out[name][ix]=quota((a/a.sum()+b/b.sum())*.5)
        out['W'][ix]=quota(x/x.sum())
    # M reproduces the exact previously released floating point and tie convention.
    out['M']=tally(task,h[:,0],h[:,1:].sum(1),1)
    for k,m in out.items():
        assert np.all(m>=1) and np.all(m[s[:,0]==0]==1)
        assert np.array_equal(np.bincount(task,weights=m),np.bincount(task)*(1+(k!='P')))
    return out


def descriptor(m,a,b):
    assert m.shape==(len(a),) and a.shape==b.shape and a.shape[1]==len(METRICS)
    p=m/m.sum()
    assert np.all(p>0)
    def one(z):
        x=z*p[:,None]
        totals=x.sum(0)
        assert np.isclose(totals[0],totals[1:5].sum(),atol=1e-14)
        den=z.sum(0)
        def ratio(num,den):
            return [float(n/d) if d>0 else None for n,d in zip(num,den,strict=True)]
        return dict(value=totals.tolist(),coverage=ratio(z[m>1].sum(0),den),
                    count=(z>0).sum(0).tolist(),reached=(z[m>1]>0).sum(0).tolist(),
                    equiv=ratio(totals**2,(x*x).sum(0)))
    x=a*p[:,None]
    y=b*p[:,None]
    cross=[float(one*two/u) if u>0 else None
           for one,two,u in zip(x.sum(0),y.sum(0),(x*y).sum(0),strict=True)]
    return dict(slots=len(p),extra_slots=int((m>1).sum()),max_copies=int(m.max()),
                total=int(m.sum()),mass_equiv=float(1/(p@p)),by88=one(a),by92=one(b),cross=cross)


def data(root):
    actor=None
    parts=[]
    for seed in RECEIPTS:
        c,actor,(t,key,first)=read(root,seed,actor)
        assert len(c)==N and signature(c)==CELL_SHA
        assert key.max()<np.iinfo(np.int64).max and first.min()>=0
        if seed==78:
            assert actor==PARENT
        parts.append(t)
    old=parts[0]+parts[1]
    assert old[:,0].sum()==35728420 and old[:,1:].sum()==979615
    assert all(x[:,0].min()>=2 for x in [old,*parts[2:]])
    return c,old,parts


def calculate(root):
    c,h,z=data(root)
    task=c%5
    laws=make(task,h)
    assert signature(laws['M'])==COPY_SHA
    a,b=map(scores,z[2:])
    out=dict(receipts=RECEIPTS, bank=BANK, cells=CELL_SHA,fields=FIELDS_V,
             totals=[u.sum(0).tolist() for u in z],
             minima=[int(u[:,0].min()) for u in z],
             measures=METRICS,arrays={k:signature(m) for k,m in laws.items()},
             arms=ARMS,profiles={})
    for k,m in laws.items():
        out['profiles'][k]=[descriptor(m[task==j],a[task==j],b[task==j]) for j in range(5)]
    return out


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(calculate(Path(sys.argv[1])/'target20'/'search'),allow_nan=False,
                     sort_keys=True,indent=2,ensure_ascii=False))
