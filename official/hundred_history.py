"""Descriptive decomposition on fixed trials. No rule here is used to construct a training dataset."""
from pathlib import Path
import json,sys
import numpy as np
from hundred_stats import WINDOWS,CODES,PAIRS
from return_times import files,digest,verify,check_slots,LABELS

WINS=tuple(WINDOWS)


def repeat(y,slots):
    # Cross-checkpoint co-failures, first on the same trial, then on another trial of the same slot.
    assert y.shape==(*slots.shape,4) and slots.ndim==1
    a=y.astype(np.int64)
    assert np.isin(a,[0,1]).all()
    keys,ids,n=np.unique(slots,return_inverse=True,return_counts=True)
    total=np.zeros((len(keys),4),dtype=np.int64)
    np.add.at(total,ids,a)
    k=a.sum(1)
    hist=np.bincount(k,minlength=5)
    matched=n[ids]>1
    num=k[matched].sum()
    same=k[matched]@(k[matched]-1)
    # For each failure remove the current trial and the current checkpoint.
    other=total[ids]-a
    alt=((other.sum(1,keepdims=True)-other)*a).sum(1)
    assert (alt>=0).all() and (alt<=3*k*(n[ids]-1)).all()
    co=float(np.sum(alt[matched]/(n[ids][matched]-1)))
    assert min(co,same)>=0 and max(co,same)<=3*num
    return dict(hist=hist.tolist(),slots=len(keys),eligible=int(matched.sum()),events=int(num),
                same=int(same),other=co,singletons=int(k[~matched].sum()))


def transition(x,y):
    assert x.shape==y.shape and x.ndim==1 and np.isin(x,range(5)).all() and np.isin(y,range(5)).all()
    a=np.bincount(x*5+y,minlength=25).reshape(5,5)
    assert np.array_equal(a.sum(1),np.bincount(x,minlength=5))
    assert np.array_equal(a.sum(0),np.bincount(y,minlength=5))
    d=a*(np.arange(5)[:,None]-np.arange(5))
    vals=[d[1:,0].sum(),d[0,1:].sum(),d[1:,1:].sum()]
    assert vals[0]>=0>=vals[1] and sum(vals)==x.sum()-y.sum()
    return dict(matrix=a.tolist(),per_point=(np.array(vals)/4).tolist(),net=float(d.sum()/4))


def slot_view(y,slots):
    assert y.shape==(*slots.shape,4)
    _,idx,n=np.unique(slots,return_inverse=True,return_counts=True)
    num=np.zeros((len(n),4),dtype=int)
    np.add.at(num,idx,y.astype(int))
    failures=num.sum(1)
    # Group by number of tested draws per initial slot, then number of checkpoints with a failure.
    windows=(num>0).sum(1)
    assert (failures<=4*n).all()
    dim=int(n.max())+1
    hits=np.zeros((dim,5),int)
    mass=np.zeros_like(hits)
    np.add.at(hits,(n,windows),1)
    np.add.at(mass,(n,windows),failures)
    one=np.bincount(n[failures==1],minlength=dim)
    assert hits.sum()==len(n) and mass.sum()==y.sum() and (one<=hits[:,1]).all()
    return hits,mass,one


def details(z,ix):
    v=[slot_view(a,s) for bank,slots in zip(z,ix,strict=True)
       for a,s in zip(bank,slots,strict=True)]
    def combine(i):
        shape=(len(ix),ix.shape[1],max(u[i].shape[0] for u in v),*v[0][i].shape[1:])
        out=np.zeros(shape,dtype=int)
        for j,u in enumerate(v):
            a,b=divmod(j,ix.shape[1])
            out[a,b,:len(u[i])]=u[i]
        return out.sum(0)
    hit,mass,one=[combine(i) for i in range(3)]
    assert hit.sum()==sum(len(np.unique(v)) for b in ix for v in b)
    assert (np.arange(hit.shape[1])*hit.sum((0,2))).sum()==ix.size
    assert mass.sum()==z.sum() and np.all(mass>=hit*np.arange(5))
    return dict(ages=hit.tolist(),events=mass.tolist(),only_once=one.tolist())

def measure(series,ix):
    # Each row has a separate trial identity even if multiple trials use the same initial slot.
    assert series.shape==(*ix.shape,4) and series.ndim==4
    assert np.isin(series,range(5)).all()
    z=(series!=0)
    grouping=[repeat(pick,slot) for ys,keys in zip(z,ix,strict=True) for pick,slot in zip(ys,keys,strict=True)]
    freq=np.array([g['hist'] for g in grouping]).reshape(*ix.shape[:2],5)
    end=np.stack([(series==i).sum((0,2)) for i in range(5)],-1)
    assert (end.sum(-1)==ix.shape[0]*ix.shape[2]).all()
    assert np.array_equal(freq.sum(0)@np.arange(5),end[:,:,1:].sum((1,2)))
    values={k:sum(r[k] for r in grouping) for k in grouping[0] if k!='hist'}
    assert values['events']+values['singletons']==z.sum()
    return dict(repeat=freq.sum(0).tolist(),counts=end.tolist(),slot_view=details(z,ix),**values)


def column(t):
    return np.bincount(t.ravel(),minlength=5)


def run(root,last):
    assert last in (88,92,100)
    span=WINS[:(88,92,100).index(last)+1]
    refs={}
    tickets={}
    results={}
    changes={}
    ix=None
    for w in span:
        for a in WINDOWS[w]:
            file=Path(f'hundredPoint{a}.json')
            raw=json.loads(file.read_bytes())
            verify(raw)
            assert raw['at']==a*1000 and raw['order'][0]=='s84plain84'
            refs[file.name]=digest(file)
            for m,key in zip(CODES,raw['order'][1:],strict=True):
                y,u=files(root,raw,key)
                check_slots(u)
                if ix is None:
                    ix=u
                np.testing.assert_array_equal(u,ix)
                assert column(y)[0]==raw['totals'][key]['success']
                tickets[m,a]=y
        for m in CODES:
            series=np.stack([tickets.pop((m,a)) for a in WINDOWS[w]],-1)
            d=results[m+'_'+w]=measure(series,ix)
            assert d['slots']==37530 and d['eligible']==102400-8383
            tickets[m,w]=(series!=0).sum(-1)
        for l,r in PAIRS:
            changes[w+'_'+l+'_'+r]=transition(tickets[r,w].ravel(),tickets[l,w].ravel())
    for w,u in zip(span,span[1:]):
        for m in CODES:
            changes[m+'_'+w+'_'+u]=transition(tickets[m,w].ravel(),tickets[m,u].ravel())
        for l,r in PAIRS:
            assert (changes[l+'_'+w+'_'+u]['net']-changes[r+'_'+w+'_'+u]['net']
                   ==changes[u+'_'+l+'_'+r]['net']-changes[w+'_'+l+'_'+r]['net'])
    return dict(end=last,inputs=refs,labels=LABELS,windows=span,groups=results,changes=changes,
                trials=ix.size,slots=37530)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))
