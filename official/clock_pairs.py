"""Pair all arms and repeats before aggregating. Never infer success from only the first action."""
import numpy as np
from rapid_stats import paired
from case_original import classify
from itertools import combinations

PAIRS=('da','ed','ea')
NAMES=('first','later','other','timeout','failure','flip')
ARMS='ade'
LABELS=('success','first','later','other','timeout')


def result(y,n):
    assert y.shape==(len(n),6) and not y[:,0].any()
    c=classify(y[:,1:],n)
    return np.select([c==0,(c==1)&(n==1),c==1,c==4],[0,1,2,4],3).astype(np.int8)


def flags(x):
    assert x.ndim==1 and np.isin(x,range(5)).all()
    r=np.column_stack([x==k for k in (1,2,3,4)]+[x!=0])
    assert np.array_equal(r[:,:4].sum(1),r[:,4])
    return r


def mean_and_flips(x,y):
    a,b=flags(x),flags(y)
    assert a.shape==b.shape
    flip=(a[:,4]!=b[:,4])
    c=np.column_stack([.5*a+.5*b,flip])
    assert c[:,4].sum()==((x!=0)&(y!=0)).sum()+flip.sum()/2.
    return c


def transition(x,y):
    # rows=earlier clock, columns=more frequent clock
    mat=np.zeros((5,5),dtype=int)
    np.add.at(mat,(x,y),1)
    assert np.array_equal(mat.sum(0),np.bincount(y,minlength=5))
    assert np.array_equal(mat.sum(1),np.bincount(x,minlength=5))
    return mat


def group(v,t):
    parts=np.array([v[t==j].sum(0) for j in range(5)])
    assert np.array_equal(v.sum(0),parts.sum(0))
    return dict(total=v.sum(0),by_task=parts)


def analyze(data,unit,stratum,boots=10000):
    assert sorted(data)==[a+b for a in ARMS for b in '12']
    assert all(k.shape==unit.shape==stratum.shape for k in data.values())
    v={a:mean_and_flips(data[a+'1'],data[a+'2']) for a in ARMS}
    by_arm={}
    for a in ARMS:
        r=group(v[a],stratum%5)
        r['runs']=[flags(data[a+j]).sum(0) for j in '12']
        r['repeat']=transition(data[a+'1'],data[a+'2'])
        by_arm[a]=r
    delta={a+b:v[a]-v[b] for a,b in PAIRS}
    np.testing.assert_array_equal(delta['da']+delta['ed'],delta['ea'])
    cross={}
    for a,b in PAIRS:
        d=group(delta[a+b],stratum%5)
        m=.5*sum(transition(data[b+j],data[a+j]) for j in '12')
        y=m.sum(0)-m.sum(1)
        np.testing.assert_array_equal(y[1:],d['total'][:4])
        assert -y[0]==d['total'][4] and d['total'][4]==d['total'][:4].sum()
        d.update(matrix=m,first_to_success=m[1,0],first_to_other=m[1,2:].sum(),
                 stayed_first=m[1,1],new_first=m[:,1].sum()-m[1,1])
        assert m[1].sum()==by_arm[b]['total'][0]
        cross[a+b]=d
    meta,bars=paired(np.column_stack(list(delta.values())),unit,stratum,120718,boots)
    keys=[k+'_'+m for k in PAIRS for m in NAMES]
    assert len(keys)==len(bars)==18
    return dict(n=len(unit),names=NAMES,labels=LABELS,by_arm=by_arm,comparisons=cross,
                family=len(keys),stats=meta,items=dict(zip(keys,bars,strict=True)))
