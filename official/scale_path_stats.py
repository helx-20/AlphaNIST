"""Matched action scales. Unit for slopes is 262,144,000 interactions after the common parent."""
import numpy as np
from rank_sensitivity import draw_by_task
from sprint_stats import design,METRICS


def paths():
    return {
        'split':[(f'z76p{a}',f'z76r{a}') for a in range(73,81)],
        'batch':[(f'z76q{a}',f'z76r{72+(a-72)*2}') for a in range(73,77)],
    }


def coefficients(cells):
    assert set(cells)=={k for group in paths().values() for pair in group for k in pair}
    assert len(cells)==len(set(cells.values()))==20 and not cells.keys()&set(cells.values())
    rules={}
    for group,pairs in paths().items():
        m=len(pairs)
        contrast=design(m)[-3:]
        stride=2 if group=='batch' else 1
        contrast[1]/=stride
        assert np.isclose(contrast[1]@np.arange(stride,9,stride),1.)
        for metric,row in zip(METRICS,contrast,strict=True):
            tiny={x:float(s*v) for v,p in zip(row,pairs,strict=True) for s,x in zip((1,-1),p)}
            native={cells[x]:v for x,v in tiny.items()}
            delta={**tiny,**{x:-v for x,v in native.items()}}
            for scale,w in [('native',native),('small',tiny),('change',delta)]:
                assert len(w)==m*(4 if scale=='change' else 2) and abs(sum(w.values()))<1.e-12
                rules[f'{group}_{metric}_{scale}']=w
    assert len(rules)==18
    return rules


def family(point,draws,order,cells):
    assert len(order)==len(set(order))==40 and set(order)==set(cells)|set(cells.values())
    rules=coefficients(cells)
    mat=np.array([[r.get(key,0.) for r in rules.values()] for key in order])
    assert point.shape==(40,) and draws.ndim==2 and draws.shape[1]==40 and len(draws)>=2
    theta=point@mat
    y=draws@mat
    assert np.isfinite(y).all() and np.isfinite(theta).all()
    for x in [theta,y]:
        assert np.allclose(x[...,2::3],x[...,1::3]-x[...,::3],rtol=1.e-11,atol=1.e-11)
    se=y.std(axis=0,ddof=1)
    good=se>1.e-11
    critical=None
    if good.any():
        z=np.abs((y[:,good]-theta[good])/se[good]).max(axis=1)
        critical=float(np.quantile(z,.95))
    out={}
    for i,(key,w) in enumerate(rules.items()):
        a=float(theta[i])
        h=float(se[i])*critical if good[i] else None
        out[key]=dict(coef=w,value=a,se=float(se[i]),joint=None if h is None else [a-h,a+h])
    return dict(rows=out,critical=critical,family=len(rules),estimable=int(good.sum()),reps=len(draws))


def compute(data,slots,cells):
    order=list(data)
    x=np.stack([data[k]['clean'] for k in order],axis=-1)
    assert x.dtype==np.bool_ and x.shape==(*slots.shape,40)
    return family(x.mean((0,1,2))*100.,draw_by_task(x,slots,5000).mean(0),order,cells)
