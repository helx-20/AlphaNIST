"""Paired 2-by-2 persistence, current effect and their interaction under a fixed M bank."""
from pathlib import Path
import json,sys
import numpy as np
from twin_panel import ARMS,CODES,AGES,BASE,M,MR,label,collect,digest,native
from probe_stats import intervals

SEED=979288
ORDER=tuple((m,a) for m in CODES for a in AGES)
NAMES=('10_00','11_01','01_00','11_10','interaction','00_P','01_P','10_P','11_P')


def effects(y):
    """Columns P,00,01,10,11 in successful outcomes, preserving batch axes."""
    assert y.shape[-1]==5 and np.isfinite(y).all()
    p,a,b,c,d=np.moveaxis(y.astype(float),-1,0)
    vals=(c-a,d-b,b-a,d-c,(d-c)-(b-a),a-p,b-p,c-p,d-p)
    return dict(zip(NAMES,vals,strict=True))


def contrast(x):
    assert x.shape[-1]==20
    y=x.reshape(*x.shape[:-1],5,4).swapaxes(-1,-2)
    out={}
    for k,v in effects(y).items():
        for j,a in enumerate(AGES):
            out[f'{k}_{a}']=v[...,j]
        out[f'{k}_mean']=v.mean(-1)
    assert len(out)==45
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
    assert y.shape==(*slots.shape,20) and slots.shape[:2]==(5,5) and np.isin(y,[0,1,2]).all()
    hits=(y==0)
    counts=np.stack([(y==k).sum((0,2)) for k in range(3)])
    assert counts.shape==(3,5,20) and (counts.sum(0)==slots.size//5).all()
    point=contrast(counts[0].sum(0)*(100./slots.size))
    boot=contrast(draw_by_task(hits,slots,reps).mean(0))
    results=intervals(point,boot,tuple(point))
    return dict(**results,trials=slots.size,groups=ORDER,counts=counts.tolist(),draws=reps,
                seed=SEED,slots=int(sum(len(np.unique(u)) for bank in slots for u in bank)))


def run(root):
    previous={}
    slots=None
    files={}
    y={}
    shas=set()
    for a in AGES:
        f=Path(f'twinPoint{a}.json')
        assert digest(f)==digest(native.HERE/f.name)
        files[f.name]=digest(f)
        point,panel,index=collect(root,a)
        assert json.loads(json.dumps(point,allow_nan=False))==json.loads(f.read_bytes())
        for k in (BASE,M,MR):
            assert point['training'][k]==previous.setdefault(k,point['training'][k])
        if slots is None:
            slots=index
        np.testing.assert_array_equal(slots,index)
        for m,c in zip(ARMS,CODES,strict=True):
            z=point['training'][label(m,a)]
            shas.add(z['sha'])
            stable=['first','initial','pilot','parent','receipt']
            if m!='plain':
                stable+=['dataset','copies','code','origin','recovery','initial_risk','initial_table']
            for col in stable:
                assert z[col]==previous.setdefault((m,col),z[col])
            v=panel[c]
            y[c,a]=v['safety'].astype(np.int8)+2*v['timeout'].astype(np.int8)
            assert np.array_equal(y[c,a]==0,v['clean'])
    assert len(shas)==20 and all(previous[k]['sha'] not in shas for k in (BASE,M,MR))
    return dict(**analyze(np.stack([y[j] for j in ORDER],axis=-1),slots),inputs=files)


if __name__=='__main__':
    import torch
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
