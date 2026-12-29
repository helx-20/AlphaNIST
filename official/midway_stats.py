"""Compare early replays with the original replay and reference. Each slot supplies its entire history."""
from pathlib import Path
import json,sys
import numpy as np
from midway_panel import CODES,AGES,at,collect,report,digest
def intervals(points,draws,names):
    assert len(set(names))==len(names)>0 and set(points)==set(draws)
    val=np.array([points[k] for k in names])
    reps=np.stack([draws[k] for k in names],axis=-1)
    assert val.shape==(len(names),) and reps.ndim==2 and len(reps)>=100
    assert np.isfinite(val).all() and np.isfinite(reps).all()
    se=reps.std(0,ddof=1)
    ok=se>1.e-11
    q=None
    if ok.any():
        maxz=np.abs((reps[:,ok]-val[ok])/se[ok]).max(axis=1)
        q=float(np.quantile(maxz,.975))
    out={}
    for k,x,e,good in zip(names,val,se,ok,strict=True):
        h=float(q*e) if good else None
        ci=[float(x-h),float(x+h)] if good else None
        sign='undefined' if not good else 'positive' if ci[0]>0 else 'negative' if ci[1]<0 else 'unresolved'
        out[k]=dict(pp=float(x),se=float(e),joint=ci,direction=sign)
    return dict(family=len(names),critical=q,items=out)


SEEDS=(970208,970224)
WINDOWS={**{str(a):(a,) for a in AGES},'full':AGES}
KEYS=(('E_MR','E_P'),('Z_MR','Z_P','Z_E'))


def order(extra):
    assert type(extra) is bool
    return tuple((m,a) for a in AGES for m in CODES[:3+extra])


def contrast(x,extra):
    labels=order(extra)
    assert x.shape[-1]==len(labels) and np.isfinite(x).all()
    cells=dict(zip(labels,np.moveaxis(x,-1,0),strict=True))
    out={}
    for w,ages in WINDOWS.items():
        y={m:np.mean([cells[m,a] for a in ages],axis=0) for m in CODES[:3+extra]}
        for k in KEYS[extra]:
            l,r=k.split('_')
            out[k+'_'+w]=y[l]-y[r]
    for k in KEYS[extra]:
        np.testing.assert_allclose(out[k+'_full'],sum(out[k+'_'+str(a)] for a in AGES)/4,atol=1.e-12,rtol=1.e-13)
    assert len(out)==(15 if extra else 10)
    return out


def draw_by_task(matrix,slots,reps,seed):
    """Stratified slot resampling. Each replicate shares all outcomes, methods and ages."""
    assert matrix.ndim==4 and slots.shape==matrix.shape[:-1]
    assert matrix.shape[:2]==(5,5) and np.isin(matrix,[-1,0,1]).all()
    assert slots.dtype.kind in 'iu' and slots.min()>=0 and reps>=100 and reps%100==0
    rng=np.random.default_rng(seed)
    x=np.zeros((5,reps,matrix.shape[-1]))
    for bank,where in zip(matrix,slots,strict=True):
        for i,(y,key) in enumerate(zip(bank,where,strict=True)):
            unique,inv=np.unique(key,return_inverse=True)
            n=np.bincount(inv)
            sums=np.stack([np.bincount(inv,weights=a) for a in y.T],axis=1)
            for j in range(0,reps,100):
                pick=rng.integers(0,len(n),size=(100,len(n)))
                # Count multiplicities once per block, including slots that never change outcomes.
                copies=np.stack([np.bincount(v,minlength=len(n)) for v in pick]).astype(float)
                denom=copies@n
                assert np.array_equal(denom,n[pick].sum(1))
                x[i,j:j+100]+=(copies@sums)/denom[:,None]
    return x*20.


def verdict(items,extra):
    m='Z' if extra else 'E'
    return {m:all(items[m+'_'+c+'_full']['direction']=='positive' for c in ('P','MR'))}


def analyze(y,slots,extra,reps=5000):
    labels=order(extra)
    assert slots.shape[:2]==(5,5) and y.shape==(*slots.shape,len(labels)) and np.isin(y,[0,1,2]).all()
    counts=np.stack([(y==k).sum((0,2)) for k in range(3)])
    assert counts.shape==(3,5,len(labels)) and (counts.sum(0)==slots.size//5).all()
    total=counts[0].sum(0)
    point=contrast(total*(100./slots.size),extra)
    boot=contrast(draw_by_task(y==0,slots,reps,SEEDS[extra]).mean(0),extra)
    result=intervals(point,boot,tuple(point))
    windows=WINDOWS
    avg={m:{w:float(np.mean([total[labels.index((m,a))] for a in ages])) for w,ages in windows.items()} for m in CODES[:3+extra]}
    status=verdict(result['items'],extra)
    return dict(**result,trials=slots.size,groups=labels,counts=counts.tolist(),draws=reps,averages=avg,status=status,
                seed=SEEDS[extra],coverage=.975,slots=int(sum(len(np.unique(u)) for bank in slots for u in bank)))


def run(root,extra):
    prefix='midwayBoth' if extra else 'midwayPoint'
    previous={}
    slots=None
    files={}
    y={}
    shas=set()
    for a in AGES:
        f=Path(f'{prefix}{a}.json')
        archived=report(f.name)
        files[f.name]=digest(f)
        point,panel,index=collect(root,a,extra)
        assert json.loads(json.dumps(point,allow_nan=False))==archived
        if slots is None:
            slots=index
        np.testing.assert_array_equal(slots,index)
        for m in CODES[:3+extra]:
            v=panel[m]
            outcome=v['safety'].astype(np.int8)+2*v['timeout'].astype(np.int8)
            assert np.array_equal(outcome==0,v['clean'])
            z=point['training'][at(a,m)[0]]
            shas.add(z['sha'])
            for column in ('initial','pilot','receipt','parent','first'):
                assert z[column]==previous.setdefault((m,column),z[column])
            y[m,a]=outcome
    assert len(shas)==len(order(extra))
    out=analyze(np.stack([y[j] for j in order(extra)],axis=-1),slots,extra)
    assert out['slots']==37530 and out['trials']==102400
    return dict(**out,inputs=files)


if __name__=='__main__':
    import torch
    torch.set_num_threads(2)
    assert sys.argv[2] in ('early','both')
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2]=='both'),indent=2,allow_nan=False))
