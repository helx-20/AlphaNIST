"""45 pre-specified clock paired comparisons over four milestones, with all lanes kept by slot."""
from pathlib import Path
import json,sys
import numpy as np
from clock_panel import ARMS,CODES as ALL,AGES,BASE,label,collect,digest,native
from probe_stats import intervals

SEED=974288
CODES=('P','D','DR','F','A','start')
ORDER=tuple((m,a) for m in CODES for a in AGES)
PAIRS=(('F','DR'),('A','DR'),('A','F'),('F','D'),('A','D'),('F','P'),('A','P'),('F','start'),('A','start'))

def contrast(x):
    assert x.shape[-1]==24 and np.isfinite(x).all()
    r=x.reshape(*x.shape[:-1],6,4)
    out={}
    for l,h in PAIRS:
        d=r[...,CODES.index(l),:]-r[...,CODES.index(h),:]
        for j,a in enumerate(AGES):
            out[f'{l}_{h}_{a}']=d[...,j]
        out[f'{l}_{h}_mean']=d.mean(axis=-1)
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
    assert y.shape==(*slots.shape,24) and slots.shape[:2]==(5,5) and np.isin(y,[0,1,2]).all()
    hits=(y==0)
    counts=np.stack([(y==k).sum((0,2)) for k in range(3)])
    assert counts.shape==(3,5,24) and (counts.sum(0)==slots.size//5).all()
    assert (y[...,20:]==y[...,20:21]).all()
    end=(~hits).sum((0,1,2)).reshape(6,4)[:,-1].tolist()
    ratio={a+'_'+b:(end[CODES.index(a)]/end[CODES.index(b)]
                     if min(end[CODES.index(a)],end[CODES.index(b)])>0 else None) for a,b in PAIRS}
    point=contrast(counts[0].sum(0)*(100./slots.size))
    boot=contrast(draw_by_task(hits,slots,reps).mean(0))
    results=intervals(point,boot,tuple(point))
    return dict(**results,trials=slots.size,groups=ORDER,counts=counts.tolist(),end_failure_ratio=ratio,
                seed=SEED,slots=int(sum(len(np.unique(u)) for bank in slots for u in bank)))


def run(root):
    previous={}
    slots=None
    files={}
    y={}
    shas=set()
    for a in AGES:
        f=Path(f'clockPoint{a}.json')
        assert digest(f)==digest(native.HERE/f.name)
        files[f.name]=digest(f)
        point,panel,index=collect(root,a)
        assert json.loads(json.dumps(point,allow_nan=False))==json.loads(f.read_bytes())
        assert point['training'][BASE]==previous.setdefault(BASE,point['training'][BASE])
        if slots is None:
            slots=index
        np.testing.assert_array_equal(slots,index)
        for m,c in zip(ARMS,ALL,strict=True):
            z=point['training'][label(m,a)]
            shas.add(z['sha'])
            for col in ('first','initial','pilot','parent','receipt','dataset','copies','code'):
                assert z[col]==previous.setdefault((m,col),z[col])
            v=panel[c]
            y[c,a]=v['safety'].astype(np.int8)+2*v['timeout'].astype(np.int8)
            assert np.array_equal(y[c,a]==0,v['clean'])
        v=panel['start']
        y['start',a]=v['safety'].astype(np.int8)+2*v['timeout'].astype(np.int8)
        assert np.array_equal(y['start',a]==0,v['clean'])
        assert np.array_equal(y['start',a],y['start',85])
    assert len(shas)==32 and previous[BASE]['sha'] not in shas
    return dict(**analyze(np.stack([y[j] for j in ORDER],axis=-1),slots),inputs=files)


if __name__=='__main__':
    import torch
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
