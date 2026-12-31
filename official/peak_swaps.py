"""Decompose fixed-size list changes into official outcomes and transient overloads among successes."""
import numpy as np
from scipy.stats import rankdata
from critical_coverage import top,groupmean
from rapid_stats import paired

TYPES=('contact','other','timeout','peak','quiet')
NAMES=('base','dense','joint','mix','aux')
TESTS=(('dense','base'),('joint','base'),('mix','joint'))
OUT=('failure','contact','peak','union')


def codes(c):
    z,h,t=c['y'],c['any'],c['contact']
    assert z.shape==h.shape==t.shape and h.dtype==t.dtype==bool
    assert np.isin(z,[0,1,2]).all() and ((~t)|((z==1)&h)).all()
    w=np.column_stack((t,(z==1)&~t,z==2,(z==0)&h,(z==0)&~h))
    assert (w.sum(1)==1).all()
    return w


def classify(x):
    assert x.shape==(5,)
    return dict(zip(TYPES,x,strict=True),failure=x[:3].sum(),union=x[:4].sum(),n=x.sum())


def auc(scores,hit,g,eligible):
    # Compare positive/negative trials only within the same bank and task.
    assert scores.shape==hit.shape==g.shape==eligible.shape
    yes=hits=0.
    for i in np.unique(g):
        k=(g==i)&eligible
        z=hit[k]
        n=int(z.sum())
        if n and n<len(z):
            hits+=rankdata(scores[k])[z].sum()-n*(n+1)/2.
            yes+=n*(len(z)-n)
    return hits/yes if yes else None


def flows(q,x,y,idx):
    # x and y are trial inclusion fractions. Match fractional ties by common mass.
    assert np.isclose(x[idx].sum(),y[idx].sum())
    u=q[idx]
    enter=classify(np.maximum(x[idx]-y[idx],0.)@u)
    leave=classify(np.maximum(y[idx]-x[idx],0.)@u)
    same=classify(np.minimum(x[idx],y[idx])@u)
    assert np.isclose(enter['n'],leave['n'])
    for k,z in enumerate(TYPES):
        np.testing.assert_allclose([same[z]+enter[z],same[z]+leave[z]],
                                   [x[idx]@u[:,k],y[idx]@u[:,k]],atol=1e-10)
    return dict(enter=enter,leave=leave,same=same)


def stats(scores,c,unit,blocks,seed,reps=10000):
    assert tuple(scores)==NAMES and np.array_equal(blocks%5,c['task'])
    q=codes(c)
    bad=q[:,:3].any(1)
    good=~bad
    peak=q[:,3]
    ok=bad|peak
    assert blocks.shape==bad.shape==unit.shape and not (bad&peak).any()
    tours={}
    ranked={}
    signals={}
    for name,y in scores.items():
        assert np.isfinite(y).all() and y.min()>=0 and y.max()<=1+1.e-6
        x=groupmean(y,unit)
        ranked[name]=x
        take=top(x,blocks)
        assert abs(take.sum()-.1*len(y))<1e-7
        tours[name]=take
        # Assign one score to a slot before filtering to successful trials.
        sub=top(x[good],blocks[good])
        allrows=np.ones_like(bad)
        signals[name]=dict(table=classify(take@q),
                           peak_success_hits=sub@peak[good],success_places=sub.sum(),
                           peak_auc=auc(x,peak,blocks,good),
                           failure_auc=auc(x,bad,blocks,allrows),
                           union_auc=auc(x,ok,blocks,allrows))
    idx=[np.ones_like(bad)]+[blocks%5==k for k in range(5)]
    names=[]
    vec=[]
    groups={}
    for i,j in TESTS:
        key=i+'_'+j
        groups[key]=[flows(q,tours[i],tours[j],k) for k in idx]
        h=groups[key][0]
        for tag,flag in zip(OUT,(bad,q[:,0],peak,ok),strict=True):
            names.append(key+'_'+tag)
            v=(tours[i]-tours[j])*flag
            np.testing.assert_allclose(v.sum(),h['enter'][tag]-h['leave'][tag],atol=1.e-9)
            vec.append(v)
        np.testing.assert_allclose(vec[-1],vec[-2]+vec[-4])
    mult,intervals=paired(np.column_stack(vec),unit,blocks,seed,reps)
    assert len(names)==len(intervals)==12
    return dict(totals=classify(q.sum(0)),methods=signals,swaps=groups,
                family=12,meta=mult,intervals=dict(zip(names,intervals,strict=True)))
