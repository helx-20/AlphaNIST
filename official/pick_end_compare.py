"""Slot-cluster inference. Compare 8 points and keep the four 0.6 interventions separate."""
from pathlib import Path
import json,sys
import numpy as np
from probe_stats import intervals
from pick_end_panel import ARMS,CODES,digest,native
from pick_parent import START
import wpick_panel as w
import clock_panel as a0
import pick_long_panel as mid
import pick_end_panel as last
import pick_end_six as six

SEED=118920
AGES=tuple(range(85,93))
PINS={'wpickPoint85.json':'9afa4c7408e9d24dc56e4e2050ca8f1b8611277e0dce4c31618c082cb689103e',
      'wpickPoint86.json':'0d6c142aa6b1cfff960c807a310d57bd1b31a8be50fdb500009b784639f80277',
      'clockPoint85.json':'bd41159b7cbee794f8acc44048efc30900cbf597ad4f28aeb6dab92009146238',
      'clockPoint86.json':'3faddd0e3e76cfc635c9bbacb68d69b20f927f23cc12a84defd39ee99ea8afe0'}
ORDER=tuple((m,a) for m in CODES for a in AGES)
PAIRS=(('W','R'),('W','P'),('W','A'))


def change(d):
    return d[...,4:].mean(axis=-1)-d[...,:4].mean(axis=-1)


def contrast(x):
    assert x.shape[-1]==32 and np.isfinite(x).all()
    r=x.reshape(*x.shape[:-1],4,8)
    out={}
    for l,h in PAIRS:
        d=r[...,CODES.index(l),:]-r[...,CODES.index(h),:]
        for j,a in enumerate(AGES):
            out[f'{l}_{h}_{a}']=d[...,j]
        out[f'{l}_{h}_early']=d[...,:4].mean(axis=-1)
        out[f'{l}_{h}_late']=d[...,4:].mean(axis=-1)
        out[f'{l}_{h}_mean']=d.mean(axis=-1)
        out[f'{l}_{h}_change']=change(d)
    out['W_change']=change(r[...,CODES.index('W'),:])
    assert len(out)==37
    return out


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
    assert y.shape==(*slots.shape,32) and slots.shape[:2]==(5,5) and np.isin(y,[0,1,2]).all()
    hits=(y==0)
    counts=np.stack([(y==k).sum((0,2)) for k in range(3)])
    assert counts.shape==(3,5,32) and (counts.sum(0)==slots.size//5).all()
    end=(~hits).sum((0,1,2)).reshape(4,8)[:,-1].tolist()
    ratio={a+'_'+b:(end[CODES.index(a)]/end[CODES.index(b)]
                     if min(end[CODES.index(a)],end[CODES.index(b)])>0 else None) for a,b in PAIRS}
    point=contrast(counts[0].sum(0)*(100./slots.size))
    boot=contrast(draw_by_task(hits,slots,reps).mean(0))
    results=intervals(point,boot,tuple(point))
    assert results['family']==37
    ok={k:results['items'][k]['direction']=='positive' for k in ('W_R_late','W_P_late','W_A_late','W_change')}
    return dict(**results,success_gate=ok,draws=reps,trials=slots.size,groups=ORDER,counts=counts.tolist(),end_failure_ratio=ratio,
                seed=SEED,slots=int(sum(len(np.unique(u)) for bank in slots for u in bank)))


def secondary(x):
    assert x.shape[-1]==8 and np.isfinite(x).all()
    raw,lower=x[...,:4],x[...,4:]
    out={}
    for l,h in PAIRS:
        i,j=CODES.index(l),CODES.index(h)
        gap=lower[...,i]-lower[...,j]
        out[l+'_'+h+'_six']=gap
        out[l+'_'+h+'_change']=gap-(raw[...,i]-raw[...,j])
    for i,c in enumerate(CODES):
        out[c+'_switch']=lower[...,i]-raw[...,i]
    assert len(out)==10
    return out


def reduced(y,slots,reps=5000):
    assert y.shape==(*slots.shape,8) and np.isin(y,[0,1,2]).all()
    success=y==0
    counts=np.stack([(y==k).sum((0,2)) for k in range(3)])
    seed=SEED+6
    point=secondary(counts[0].sum(0)*(100./slots.size))
    boot=secondary(draw_by_task(success,slots,reps,seed).mean(0))
    results=intervals(point,boot,tuple(point))
    assert results['family']==10
    return dict(**results,draws=reps,trials=slots.size,seed=seed,counts=counts.tolist(),order=CODES*2)


def panel(root,fn,age,path,bound,slots):
    file=Path(path)
    h=digest(file)
    assert h==digest(native.HERE/file.name)==PINS.get(path,h)
    assert bound.setdefault(path,h)==h
    d,t,ix=fn(root,age)
    assert ix.shape==(5,5,4096) and d['trials']==102400 and d['slots']==37530
    assert json.loads(json.dumps(d,allow_nan=False))==json.loads(file.read_bytes())
    if slots is not None:
        np.testing.assert_array_equal(slots,ix)
    for i,r in enumerate(d['records']):
        assert all(log['gpu']==[0,0,1,0,1][i] for log in r['logs'].values())
    return d,t,ix


def index(root,a,files,slots):
    assert a in AGES
    if a<=86:
        d,v,slots=panel(root,w.collect,a,f'wpickPoint{a}.json',files,slots)
        control,u,_=panel(root,a0.collect,a,f'clockPoint{a}.json',files,slots)
        for col in ('clean','timeout','safety'):
            np.testing.assert_array_equal(v['P'][col],u['P'][col])
        assert w.label('plain',a)==a0.label('plain',a)
        assert d['training'][w.label('plain',a)]==control['training'][w.label('plain',a)]
        data={k:d['training'][w.label(m,a)] for k,m in zip(CODES[:3],ARMS[:3])}
        data['A']=control['training'][a0.label('stepwise',a)]
        return data,{**{k:v[k] for k in CODES[:3]},'A':u['A']},slots
    lib,name=(mid,'Long') if a<=90 else (last,'End')
    d,v,slots=panel(root,lib.collect,a,f'pick{name}Point{a}.json',files,slots)
    return {k:d['training'][lib.label(m,a)] for k,m in zip(CODES,ARMS)},v,slots


def status(v):
    r=v['safety'].astype(np.int8)+2*v['timeout'].astype(np.int8)
    assert np.array_equal(r==0,v['clean']) and np.isin(r,[0,1,2]).all()
    return r


def check(z,c,a,previous):
    i=2 if c in ('W','R') else 4
    base=84+i*((a-85)//i)
    assert z['age']==a*1000 and not z['entropy_off'] and z['entropy_on']==(a-base)*1000
    assert z['parent']==(START if base==84 else previous[c,base]['sha'])
    if a!=base+1:
        for col in ('first','initial','pilot','parent','receipt','dataset','copies','code'):
            assert z.get(col)==previous[c,base+1].get(col),(c,a,col)
    previous[c,a]=z


def run(root):
    previous={}
    slots=None
    files={}
    y={}
    for a in AGES:
        data,v,slots=index(root,a,files,slots)
        for c,z in data.items():
            check(z,c,a,previous)
            y[c,a]=status(v[c])
    assert len({z['sha'] for z in previous.values()})==32
    main=analyze(np.stack([y[j] for j in ORDER],axis=-1),slots)
    d,v,_=panel(root,six.inspect,92,'pickEndSix92.json',files,slots)
    for c in CODES:
        assert d['training'][d['codes'][c]]==previous[c,92]
    low=reduced(np.stack([y[c,92] for c in CODES]+[status(v[c]) for c in CODES],axis=-1),slots)
    assert np.array_equal(np.array(main['counts'])[...,7::8],np.array(low['counts'])[...,:4])
    return dict(native=main,scaled=low,files=files)


if __name__=='__main__':
    import torch
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
