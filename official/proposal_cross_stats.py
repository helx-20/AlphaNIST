"""Paired contrasts across frozen and updating proposals on a single replayed test panel."""
import numpy as np
from fixed_stats import SIZES, SEED, REPS, grouped, draw, family
from sprint_stats import design, METRICS
from replica_metric import check_slots

ARMS=('P','S','Q','T')
GROUPS=('plain','fork','change')
KEYS=tuple(f'{k}_{m}' for k in GROUPS for m in METRICS)


def differences(v):
    assert v.shape[-2:]==(8,4) and np.isfinite(v).all()
    p,s,q,t=np.moveaxis(v.astype(float),-1,0)
    x,y=q-p,t-s
    z=(t-q)-(s-p)
    assert np.allclose(z,y-x,rtol=0,atol=1.e-12)
    return np.stack((x,y,z),axis=-2)


def transform(v):
    d=differences(v)
    a=d@design(8)[-3:].T
    assert np.allclose(a[...,0],d.mean(-1),rtol=0,atol=1.e-12)
    assert np.allclose(a[...,2],d[...,4:].mean(-1)-d[...,:4].mean(-1),rtol=0,atol=1.e-12)
    return a.reshape((*v.shape[:-2],9))


def intervals(pp,boot):
    v,y=transform(pp),transform(boot)
    assert v.shape==(9,) and y.ndim==2 and len(y)>1
    se=y.std(0,ddof=1)
    valid=se>1.e-11
    c=None
    if valid.any():
        c=float(np.quantile(np.abs((y[:,valid]-v[valid])/se[valid]).max(1),.95))
    rows={}
    for name,u,s,ok in zip(KEYS,v,se,valid,strict=True):
        h=s*c if ok else None
        rows[name]=dict(pp=float(u),se=float(s),joint=[float(u-h),float(u+h)] if ok else None)
    return dict(family=9,defined=int(valid.sum()),critical=c,rows=rows)


def with_draw_metadata(values):
    assert not {'seed','reps','clusters'}.intersection(values)
    return dict(seed=SEED,reps=REPS,clusters=list(SIZES),**values)


def analyze(x,slots):
    check_slots(slots)
    assert x.shape==(5,5,4096,8,4) and x.dtype==np.bool_
    # Check the interaction identity even within each individual lane.
    u=x.astype(np.int8)
    p,s,q,t=np.moveaxis(u,-1,0)
    assert np.array_equal((t-q)-(s-p),(t-s)-(q-p))
    points=x.mean((0,1,2))*100.
    rng=np.random.default_rng(SEED)
    summ=np.zeros((REPS,8,4))
    for j,count in enumerate(SIZES):
        n,b=grouped(x[:,j].reshape(5,4096,32),slots[:,j])
        assert len(n)==count and n.sum()==20480 and n.max()<=12
        summ+=draw(n,b,rng,REPS).reshape(REPS,8,4)
    boot=summ*20.
    control=family(points[:,3]-points[:,2],boot[:,:,3]-boot[:,:,2])
    report=dict(seed=SEED,reps=REPS,clusters=list(SIZES),counts=x.sum((0,1,2)).tolist(),
                arms=list(ARMS),delta=differences(points).tolist(),**intervals(points,boot))
    return report,with_draw_metadata(control)
