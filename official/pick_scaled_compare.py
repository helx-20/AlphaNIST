"""Twelve predeclared comparisons under the 0.6 multiplier, paired for all arms and checkpoints."""
import sys,json
from pathlib import Path
import numpy as np
from probe_stats import intervals
from pick_scaled_panel import ENDS,inspect,bound,ARMS,verify,new

SEED=118906
ORDER=tuple((c,a) for a in ENDS for c in ARMS)


def contrast(x):
    assert x.shape[-1]==len(ORDER)==12 and np.isfinite(x).all()
    d={str(a)+c:x[...,i] for i,(c,a) in enumerate(ORDER)}
    out={f'W_{c}_{a}':d[str(a)+'W']-d[str(a)+c] for a in ENDS for c in ('R','P','A')}
    for a,b in ((88,86),(90,88),(90,86)):
        out[f'W_{a}_{b}']=d[str(a)+'W']-d[str(b)+'W']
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
    assert y.shape==(*slots.shape,12) and slots.shape[:2]==(5,5) and np.isin(y,[0,1,2]).all()
    hits=(y==0)
    counts=np.stack([(y==k).sum((0,2)) for k in range(3)])
    assert counts.shape==(3,5,12) and (counts.sum(0)==slots.size//5).all()
    point=contrast(counts[0].sum(0)*(100./slots.size))
    boot=contrast(draw_by_task(hits,slots,reps).mean(0))
    results=intervals(point,boot,tuple(point))
    assert results['family']==12
    groups=[c+str(a) for c,a in ORDER]
    zero=[k for k,b in boot.items() if np.max(abs(b))<1e-11 and abs(point[k])<1e-11]
    for k in zero:
        assert results['items'][k]['joint'] is None
    return dict(**results,zero=zero,draws=reps,trials=slots.size,groups=groups,counts=counts.tolist(),
                seed=SEED,slots=int(sum(len(np.unique(u)) for bank in slots for u in bank)))


def run(root):
    files={}
    slots=None
    success={}
    data={}
    seen=set()
    parents={}
    for a in ENDS:
        path=Path(f'pickScaledPoint{a}.json')
        old=bound(path,files)
        d,panel,index=inspect(root,a)
        assert old==json.loads(json.dumps(d,allow_nan=False))
        verify(old)
        if slots is None:
            slots=index
        np.testing.assert_array_equal(slots,index)
        for c in ARMS:
            k=new.key(c+str(a))
            rec=d['training'][k]
            seen.add(rec['sha'])
            if a==90 or (c in 'WR' and a==88):
                assert rec['parent']==parents[c]
            else:
                assert rec['parent']=='717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa'
            parents[c]=rec['sha']
            v=panel[c]
            data[c,a]=v['safety'].astype(np.int8)+2*v['timeout'].astype(np.int8)
            assert np.array_equal(data[c,a]==0,v['clean'])
            success[c+str(a)]=int(v['clean'].sum())
    assert len(seen)==12
    result=analyze(np.stack([data[j] for j in ORDER],axis=-1),slots)
    assert result['slots']==37530 and result['trials']==102400
    return dict(**result,success=success,inputs=files)


if __name__=='__main__':
    import torch
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
