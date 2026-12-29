"""Future-only comparisons. Six internal pairs see all 12 points. Legacy controls use matched windows."""
from pathlib import Path
import json,sys
import numpy as np
from seven_panel import CODES,AGES,BASE,at,codes,collect,origin,report,digest,EXTERNAL
from probe_stats import intervals

SEED=970100
FIRST=(89,90,91,92)
LAST=(97,98,99,100)
PAIRS=(('DR','D'),('F','D'),('A','D'),('F','DR'),('A','DR'),('A','F'),('D','M'),('DR','MR'),
       *[(m,'P') for m in CODES])
ORDER=tuple((m,a) for a in AGES for m in codes(a))


def periods(l,r):
    assert (l,r) in PAIRS
    return {'all':AGES if r in CODES else FIRST+LAST,'early':FIRST,'late':LAST}


def contrast(x):
    assert x.shape[-1]==len(ORDER)==75 and np.isfinite(x).all()
    cells={k:x[...,j] for j,k in enumerate(ORDER)}
    out={}
    for l,r in PAIRS:
        stem=l+'_'+r+'_'
        means={w:np.stack([cells[l,a]-cells[r,a] for a in ages],-1).mean(-1)
               for w,ages in periods(l,r).items()}
        out[stem+'all']=means['all']
        out[stem+'late']=means['late']
        out[stem+'change']=means['late']-means['early']
    for w in ('all','late','change'):
        np.testing.assert_allclose(out['A_D_'+w],out['A_F_'+w]+out['F_DR_'+w]+out['DR_D_'+w],atol=1.e-12,rtol=1.e-13)
    assert len(out)==36
    return out


def transfers(y):
    result={}
    for l,r in PAIRS:
        result[l+'_'+r]={}
        for a in AGES:
            if r not in codes(a):
                continue
            left,right=(y[...,ORDER.index((m,a))].reshape(-1) for m in (l,r))
            t=np.bincount(3*right+left,minlength=9).reshape(3,3)
            assert t.sum()==left.size
            assert t[:,0].sum()-t[0,:].sum()==(left==0).sum()-(right==0).sum()
            result[l+'_'+r][a]=t.tolist()
    return result


def draw_by_task(matrix,slots,reps,seed=SEED):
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


def analyze(y,slots,reps=5000):
    assert slots.shape[:2]==(5,5) and y.shape==(*slots.shape,len(ORDER)) and np.isin(y,[0,1,2]).all()
    counts=np.stack([(y==k).sum((0,2)) for k in range(3)])
    assert counts.shape==(3,5,len(ORDER)) and (counts.sum(0)==slots.size//5).all()
    total=counts[0].sum(0)
    point=contrast(total*(100./slots.size))
    boot=contrast(draw_by_task(y==0,slots,reps).mean(0))
    result=intervals(point,boot,tuple(point))
    windows={'early':FIRST,'mid':(93,94,95,96),'late':LAST}
    avg={m:{w:float(np.mean([total[ORDER.index((m,a))] for a in ages])) for w,ages in windows.items()
            if m in CODES or w!='mid'} for m in (*CODES,*EXTERNAL)}
    status={}
    for l,r in PAIRS:
        key=l+'_'+r
        positive=lambda v: result['items'][key+'_'+v]['direction']=='positive'
        level=positive('all') and positive('late')
        status[key]=dict(advantage=level,advantage_grew=level and positive('change'))
    return dict(**result,trials=slots.size,groups=ORDER,counts=counts.tolist(),draws=reps,averages=avg,status=status,
                transfers=transfers(y),
                seed=SEED,slots=int(sum(len(np.unique(u)) for bank in slots for u in bank)))


def run(root):
    previous={}
    slots=None
    files={}
    y={}
    shas=set()
    for a in AGES:
        f=Path(f'sevenPoint{a}.json')
        archived=report(f.name)
        files[f.name]=digest(f)
        point,panel,index=collect(root,a)
        assert json.loads(json.dumps(point,allow_nan=False))==archived
        start=point['training'][BASE]
        assert start==previous.setdefault(BASE,start)
        if slots is None:
            slots=index
        np.testing.assert_array_equal(slots,index)
        for m in ('start',*codes(a)):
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
    assert len(shas)==len(ORDER) and previous[BASE]['sha'] not in shas
    out=analyze(np.stack([y[j] for j in ORDER],axis=-1),slots)
    assert out['slots']==37530 and out['trials']==102400
    return dict(**out,inputs=files)


if __name__=='__main__':
    import torch
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
