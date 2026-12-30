"""Twenty-five paired comparisons across four milestones. Never resample the methods separately."""
from pathlib import Path
import json,sys
import numpy as np
from pick_long_panel import ARMS,CODES,AGES,origin,label,collect,digest,native
from probe_stats import intervals

SEED=118900
ORDER=tuple((m,a) for m in CODES for a in AGES)
PAIRS=(('W','R'),('W','P'),('W','A'))


def change(d):
    return d[...,2:].mean(axis=-1)-d[...,:2].mean(axis=-1)


def contrast(x):
    assert x.shape[-1]==16 and np.isfinite(x).all()
    r=x.reshape(*x.shape[:-1],4,4)
    out={}
    for l,h in PAIRS:
        d=r[...,CODES.index(l),:]-r[...,CODES.index(h),:]
        for j,a in enumerate(AGES):
            out[f'{l}_{h}_{a}']=d[...,j]
        out[f'{l}_{h}_early']=d[...,:2].mean(axis=-1)
        out[f'{l}_{h}_late']=d[...,2:].mean(axis=-1)
        out[f'{l}_{h}_mean']=d.mean(axis=-1)
        out[f'{l}_{h}_change']=change(d)
    out['W_change']=change(r[...,CODES.index('W'),:])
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


def analyze(y,slots,reps=5000):
    assert y.shape==(*slots.shape,16) and slots.shape[:2]==(5,5) and np.isin(y,[0,1,2]).all()
    hits=(y==0)
    counts=np.stack([(y==k).sum((0,2)) for k in range(3)])
    assert counts.shape==(3,5,16) and (counts.sum(0)==slots.size//5).all()
    end=(~hits).sum((0,1,2)).reshape(4,4)[:,-1].tolist()
    ratio={a+'_'+b:(end[CODES.index(a)]/end[CODES.index(b)]
                     if min(end[CODES.index(a)],end[CODES.index(b)])>0 else None) for a,b in PAIRS}
    point=contrast(counts[0].sum(0)*(100./slots.size))
    boot=contrast(draw_by_task(hits,slots,reps).mean(0))
    results=intervals(point,boot,tuple(point))
    assert results['family']==25
    ok={k:results['items'][k]['direction']=='positive' for k in ('W_R_late','W_P_late','W_A_late','W_change')}
    return dict(**results,success_gate=ok,draws=reps,trials=slots.size,groups=ORDER,counts=counts.tolist(),end_failure_ratio=ratio,
                seed=SEED,slots=int(sum(len(np.unique(u)) for bank in slots for u in bank)))


def run(root):
    previous={}
    slots=None
    files={}
    y={}
    shas=set()
    for a in AGES:
        f=Path(f'pickLongPoint{a}.json')
        assert digest(f)==digest(native.HERE/f.name)
        files[f.name]=digest(f)
        point,panel,index=collect(root,a)
        assert json.loads(json.dumps(point,allow_nan=False))==json.loads(f.read_bytes())
        if slots is None:
            slots=index
        np.testing.assert_array_equal(slots,index)
        for m,c in zip(ARMS,CODES,strict=True):
            z=point['training'][label(m,a)]
            shas.add(z['sha'])
            for col in ('first','initial','pilot','parent','receipt','dataset','copies','code'):
                assert z.get(col)==previous.setdefault((m,origin(a),col),z.get(col))
            if a==88:
                previous[m,'end']=z['sha']
            if a>=89:
                assert z['parent']==previous[m,'end']
            v=panel[c]
            y[c,a]=v['safety'].astype(np.int8)+2*v['timeout'].astype(np.int8)
            assert np.array_equal(y[c,a]==0,v['clean'])
    assert len(shas)==16
    return dict(**analyze(np.stack([y[j] for j in ORDER],axis=-1),slots),inputs=files)


if __name__=='__main__':
    import torch
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
