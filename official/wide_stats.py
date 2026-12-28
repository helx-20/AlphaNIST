"""Compare coverage-balanced sampling with and without retry. Each slot supplies its entire history."""
from pathlib import Path
import json,sys
import numpy as np
from wide_panel import CODES,AGES,BASE,at,collect,origin,report,digest
from probe_stats import intervals

SEED=9716192
WINDOWS={'first':AGES[:4],'second':AGES[4:],'full':AGES}
ENDPOINTS={'88':(88,),'92':(92,)}
KEYS=('V_M','VR_MR','VR_V','MR_M','interaction','V_P','VR_P')


def order(cool):
    return (('start',84),)+tuple((m,a) for a in ((88,92) if cool else AGES) for m in CODES)


def contrast(x,cool=False):
    labels=order(cool)
    assert x.shape[-1]==len(labels)==(11 if cool else 41) and np.isfinite(x).all()
    cells=dict(zip(labels,np.moveaxis(x,-1,0),strict=True))
    out={}
    for w,ages in (ENDPOINTS if cool else WINDOWS).items():
        y={m:np.mean([cells[m,a] for a in ages],axis=0) for m in CODES}
        for k in KEYS:
            if k=='interaction':
                effect=(y['VR']-y['V'])-(y['MR']-y['M'])
                np.testing.assert_allclose(effect,out['VR_MR_'+w]-out['V_M_'+w],atol=1.e-12,rtol=1.e-13)
            else:
                l,r=k.split('_')
                effect=y[l]-y[r]
            out[k+'_'+w]=effect
    if not cool:
        for k in KEYS:
            np.testing.assert_allclose(2*out[k+'_full'],out[k+'_first']+out[k+'_second'],atol=1.e-12,rtol=1.e-13)
    assert len(out)==(14 if cool else 21)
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
    return dict(V=better('V_P') and better('V_M'),VR=better('VR_P') and better('VR_MR'),
                larger_retry_effect=better('interaction'))


def analyze(y,slots,reps=5000,cool=False):
    labels=order(cool)
    assert slots.shape[:2]==(5,5) and y.shape==(*slots.shape,len(labels)) and np.isin(y,[0,1,2]).all()
    counts=np.stack([(y==k).sum((0,2)) for k in range(3)])
    assert counts.shape==(3,5,len(labels)) and (counts.sum(0)==slots.size//5).all()
    total=counts[0].sum(0)
    point=contrast(total*(100./slots.size),cool)
    boot=contrast(draw_by_task(y==0,slots,reps).mean(0),cool)
    result=intervals(point,boot,tuple(point))
    windows=ENDPOINTS if cool else WINDOWS
    avg={m:{w:float(np.mean([total[labels.index((m,a))] for a in ages])) for w,ages in windows.items()} for m in CODES}
    status=None if cool else verdict(result['items'])
    return dict(**result,trials=slots.size,groups=labels,counts=counts.tolist(),draws=reps,averages=avg,status=status,
                seed=SEED,slots=int(sum(len(np.unique(u)) for bank in slots for u in bank)))


def run(root):
    previous={}
    slots=None
    files={}
    y={}
    shas=set()
    for a in AGES:
        f=Path(f'widePoint{a}.json')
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
    assert len(shas)==40 and previous[BASE]['sha'] not in shas
    out=analyze(np.stack([y[j] for j in order(False)],axis=-1),slots)
    assert out['slots']==37530 and out['trials']==102400
    return dict(**out,inputs=files)


if __name__=='__main__':
    import torch
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
