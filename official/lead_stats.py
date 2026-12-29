"""Compare two late-recovery rules with the original replay and reference. Each slot supplies its entire history."""
from pathlib import Path
import json,sys
import numpy as np
from lead_panel import CODES,AGES,BASE,at,collect,origin,report,digest
from probe_stats import intervals

SEED=9708324
WINDOWS={**{str(a):(a,) for a in AGES},'full':AGES}
KEYS=('T8_MR','T24_MR','T24_T8','T8_P','T24_P')


def order():
    return (('start',84),)+tuple((m,a) for a in AGES for m in CODES)


def contrast(x):
    labels=order()
    assert x.shape[-1]==len(labels)==21 and np.isfinite(x).all()
    cells=dict(zip(labels,np.moveaxis(x,-1,0),strict=True))
    out={}
    for w,ages in WINDOWS.items():
        y={m:np.mean([cells[m,a] for a in ages],axis=0) for m in CODES}
        for k in KEYS:
            l,r=k.split('_')
            out[k+'_'+w]=y[l]-y[r]
        np.testing.assert_allclose(out['T24_T8_'+w],out['T24_MR_'+w]-out['T8_MR_'+w],atol=1.e-12,rtol=1.e-13)
    for k in KEYS:
        np.testing.assert_allclose(out[k+'_full'],sum(out[k+'_'+str(a)] for a in AGES)/4,atol=1.e-12,rtol=1.e-13)
    assert len(out)==25
    return out


def draw_by_task(matrix,slots,reps):
    """Stratified slot resampling. Each replicate shares all outcomes, methods and ages."""
    assert matrix.ndim==4 and slots.shape==matrix.shape[:-1]
    assert matrix.shape[:2]==(5,5) and np.isin(matrix,[-1,0,1]).all()
    assert slots.dtype.kind in 'iu' and slots.min()>=0 and reps>=100 and reps%100==0
    rng=np.random.default_rng(SEED)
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


def verdict(items):
    def better(k):
        return items[k+'_full']['direction']=='positive'
    return dict(T8=better('T8_P') and better('T8_MR'),T24=better('T24_P') and better('T24_MR'),
                advance=items['T24_T8_full']['direction'])


def analyze(y,slots,reps=5000):
    labels=order()
    assert slots.shape[:2]==(5,5) and y.shape==(*slots.shape,len(labels)) and np.isin(y,[0,1,2]).all()
    counts=np.stack([(y==k).sum((0,2)) for k in range(3)])
    assert counts.shape==(3,5,len(labels)) and (counts.sum(0)==slots.size//5).all()
    total=counts[0].sum(0)
    point=contrast(total*(100./slots.size))
    boot=contrast(draw_by_task(y==0,slots,reps).mean(0))
    result=intervals(point,boot,tuple(point))
    windows=WINDOWS
    avg={m:{w:float(np.mean([total[labels.index((m,a))] for a in ages])) for w,ages in windows.items()} for m in CODES}
    status=verdict(result['items'])
    return dict(**result,trials=slots.size,groups=labels,counts=counts.tolist(),draws=reps,averages=avg,status=status,
                seed=SEED,slots=int(sum(len(np.unique(u)) for bank in slots for u in bank)))


def run(root):
    previous={}
    slots=None
    files={}
    y={}
    shas=set()
    for a in AGES:
        f=Path(f'leadPoint{a}.json')
        archived=report(f.name)
        files[f.name]=digest(f)
        point,panel,index=collect(root,a)
        assert json.loads(json.dumps(point,allow_nan=False))==archived
        start=point['training'][BASE]
        assert start==previous.setdefault(BASE,start)
        if slots is None:
            slots=index
        np.testing.assert_array_equal(slots,index)
        for m in ('start',*CODES):
            v=panel[m]
            outcome=v['safety'].astype(np.int8)+2*v['timeout'].astype(np.int8)
            assert np.array_equal(outcome==0,v['clean'])
            if m=='start':
                np.testing.assert_array_equal(outcome,y.setdefault(('start',84),outcome))
                continue
            z=point['training'][at(a,m)[0]]
            shas.add(z['sha'])
            for column in ('initial','pilot','receipt','parent','first'):
                assert z[column]==previous.setdefault((origin(a),m,column),z[column])
            y[m,a]=outcome
    assert len(shas)==20 and previous[BASE]['sha'] not in shas
    out=analyze(np.stack([y[j] for j in order()],axis=-1),slots)
    assert out['slots']==37530 and out['trials']==102400
    return dict(**out,inputs=files)


if __name__=='__main__':
    import torch
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
