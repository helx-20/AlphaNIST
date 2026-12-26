"""One pre-specified family for both comparisons, both execution scales, all ages."""
from itertools import product

import numpy as np
from probe_stats import intervals,AGES,RESULTS
from rank_sensitivity import draw_by_task
from sprint_stats import design,labels

LEVELS=('native','scaled')
REF=('sprint','plain')
NEW='opposed'
METHODS=(*REF,NEW)
ORDER=tuple(product(LEVELS,METHODS,AGES))
NAMES=tuple(f'{scale}_{m}_{k}' for scale,m,k in product(LEVELS,REF,labels(8)))
assert len(NAMES)==len(set(NAMES))==44


def contrast(y):
    """Return the 44 registered contrasts and 22 control contrasts for verification."""
    assert y.shape[-1]==len(ORDER) and np.isfinite(y).all()
    a=y.reshape(*y.shape[:-1],2,3,8)
    x={}
    known={}
    for j,scale in enumerate(LEVELS):
        s,b,o=a[...,j,0,:],a[...,j,1,:],a[...,j,2,:]
        for m,d in zip(REF,(o-s,o-b),strict=True):
            g=d@design(8).T
            for i,k in enumerate(labels(8)):
                x[f'{scale}_{m}_{k}']=g[...,i]
        check=(s-b)@design(8).T
        for i,k in enumerate(labels(8)):
            name=f'overall_sprint_plain_{scale}_{k}'
            known[name]=check[...,i]
            np.testing.assert_allclose(x[f'{scale}_plain_{k}']-x[f'{scale}_sprint_{k}'],
                                       known[name],atol=1e-10,rtol=0)
    assert tuple(x)==NAMES and len(known)==22
    return x,known


def decisions(items):
    assert set(items)==set(NAMES)
    out={}
    for m in REF:
        rows=[items[f'native_{m}_{k}'] for k in ('mean','slope','shift')]
        ok=[z['joint'][0]>0 if z['joint'] is not None else None for z in rows]
        out[m]=dict(average=ok[0],slope=ok[1],shift=ok[2],
                    accelerating=all(ok) if None not in ok else None)
    return out


def analyze(raw,slots,control,reps=5000):
    assert set(raw)==set(ORDER) and slots.shape[:2]==(5,5) and slots.dtype.kind in 'iu'
    data=[np.stack([raw[k][out] for k in ORDER],axis=-1) for out in RESULTS]
    assert all(z.dtype==np.bool_ and z.shape==slots.shape+(48,) for z in data)
    assert (np.add.reduce(data,dtype=np.int8)==1).all()
    counts=np.stack([z.sum((0,2)) for z in data])
    assert counts.shape==(3,5,48) and (counts.sum(0)==5*slots.shape[2]).all()
    total=counts[0].sum(0)*(100./slots.size)
    x,prior=contrast(total)
    y,rep=contrast(draw_by_task(data[0],slots,reps).mean(0))
    assert control['family']==len(control['items'])==216
    for k in prior:
        original=control['items'][k]
        np.testing.assert_allclose([prior[k],np.std(rep[k],ddof=1)],
                                   [original['pp'],original['se']],rtol=0,atol=1e-10)
    result=intervals(x,y,NAMES)
    return dict(**result,decisions=decisions(result['items']),seed=7341,draws=reps,strata=25,
                order=ORDER,counts=counts.tolist(),outcomes=RESULTS,checked=len(prior))
