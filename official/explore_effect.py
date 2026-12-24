"""Descriptive, matched history contrasts conditional on the locked winner failing to replicate."""
import numpy as np
from explore_condition import CANDIDATE,CONTROL,SELECTED,FIRST
from search_scoring import contrasts

METHODS=(CONTROL,SELECTED,CANDIDATE)
AGES=(57000,58000,59000)


def labels():
    return [f'{m}_{end}_{s}' for m in METHODS[:2] for end in ('last','mean') for s in (*FIRST,'both')]


def table(y):
    """3 snapshots x two training seeds x three arms x bank x task x lane."""
    assert y.ndim==6 and y.shape[:3]==(3,2,3) and y.dtype==np.bool_
    clean=y.astype(np.int8)
    parts=[]
    for i in range(2):
        difference=clean[:,:,2]-clean[:,:,i]
        for group in (difference[-1],difference.mean(0)):
            parts.extend([group[0],group[1],group.mean(0)])
    return np.stack(parts,-1)


def analyze(state,slots,reps=5000):
    assert state.shape==(3,2,3,*slots.shape) and slots.shape[:2]==(5,5)
    assert state.dtype.kind in 'iu' and np.isin(state,[0,1,2]).all()
    output={}
    names=labels()
    outcomes=('clean','safety','timeout')
    for i,title in enumerate(outcomes):
        y=state==i
        x=table(y)
        ci=contrasts(x,slots,names,reps) if title=='clean' else {}
        for k,name in enumerate(names):
            d=x[...,k]
            item=output.setdefault(name,{})
            n=float(d.sum())
            item[title]=dict(net=n,by_task=d.sum((0,2)).tolist(),by_bank=d.sum((1,2)).tolist())
            if title=='clean':
                item['ci']=ci[name]
                assert abs(n*100/slots.size-item['ci']['macro']['pp'])<1.e-10
    for rec in output.values():
        for k in ('net','by_task','by_bank'):
            assert np.allclose(sum(np.asarray(rec[t][k]) for t in outcomes),0.,atol=1.e-8,rtol=0)
    for m in METHODS[:2]:
        for w in ('last','mean'):
            a,b,c=[output[f'{m}_{w}_{s}'] for s in (*FIRST,'both')]
            for t in outcomes:
                assert abs((a[t]['net']+b[t]['net'])*.5-c[t]['net'])<1e-8
    success=(state==0).sum((3,4,5))
    for w,expected in [('last',success[-1]),('mean',success.mean(0))]:
        for s,y in zip((*FIRST,'both'),(*expected,expected.mean(0)),strict=True):
            change=[]
            for j,m in enumerate(METHODS[:2]):
                val=output[f'{m}_{w}_{s}']['clean']['net']
                assert abs(val-(y[2]-y[j]))<1e-8
                change.append(val)
            assert abs(change[0]-change[1]-(y[1]-y[0]))<1e-8
    return dict(methods=list(METHODS),ages=list(AGES),seeds=list(FIRST),successful=success.tolist(),
                stats=output,reps=reps,exploratory=True)
