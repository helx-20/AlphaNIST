"""Same initial standard-deviation vector for all three 88k policies."""
from pathlib import Path
import sys,json
import numpy as np
import torch
from dense_scale_panel import (read,audit,lanes,summary,five_log,
                               STAMP,TASKS,verify,check_slots,indicators)
import restart_noise as crossed
import common_noise as current
from common_noise import (origins,make,metadata,digest,endpoint,PLAN,PAST,CELLS,
                          NAMES,CARDS,BANKS,SEEDS,HERE)
from probe_stats import intervals

SEED=978830
PAIR=('MR_M','MR_P','M_P')
OLDER=(*NAMES,crossed.NAMES[1])
ORDER=(*OLDER,*CELLS,'x97nr88')
SOURCES={'returnPoint88.json':PAST['returnPoint88.json'],
         'noiseSwap97both.json':'f2244c715ef2a213d975ba57aa146390a663cd977870e34398d795f830003efa',
         'noiseCommon97both.json':'8a8869271e0c4e85078684332436280abf8234c6710e000014659dd1e8379ec4'}


def models(root):
    baseline,swaps,extra=[read(Path(f),h) for f,h in SOURCES.items()]
    verify(baseline)
    assert digest(HERE/'restart_noise.py')=='f5ae03c953703d9cbb5f8af523d8b42c65b8037f608f5406bd55a44958a5195b'
    assert make(root,'both',False)==extra and crossed.make(root,'both',False)==swaps
    origin=origins(root)
    other=crossed.origins(root)
    assert origin[0]==other[0]
    paths={}
    for k,(p,r) in zip(OLDER,[*origin,other[1]],strict=True):
        assert r==baseline['training'][k]
        paths[k]=p,r['sha'],r['log']
    for k in ORDER[4:]:
        mod,src=(crossed,swaps) if k=='x97nr88' else (current,extra)
        record=src['models'][k]
        assert record['name']==ORDER[ORDER.index(k)-3]
        assert record['donor']==origin[0][1]['sha'] and record['multiplier']==1.
        assert src['probe'][k]['donated']==swaps['probe']['x97nr88']['donated']
        paths[k]=mod.endpoint(root,k),record['sha'],SOURCES[mod.metadata(k).name]
    assert tuple(paths)==ORDER and len({p[1] for p in paths.values()})==7
    assert all(digest(p)==sha for p,sha,h in paths.values())
    return paths,dict.fromkeys(OLDER,baseline)


def aligned(root):
    paths,past=models(root)
    records,keys,y=[],[],[]
    for i,(s,h) in enumerate(BANKS.items()):
        fd=root/'fiveBanks'/str(s)
        assert s==SEEDS[i] and digest(fd/'bank.pt')==h
        rec,raw,ix=audit(fd,s,{k:(k,paths[k][0]) for k in ORDER})
        logs={}
        z=[]
        for k in ORDER:
            p,sig,prior=paths[k]
            row=rec['models'][k]
            assert row['sha']==sig
            logs[k]=five_log('original',k,s,row,p,prior,fd)
            assert logs[k]['gpu']==CARDS[i]
            if k in past:
                r=past[k]['records'][i]
                assert all(rec[t]==r[t] for t in ('seed','bank','initial','slots'))
                assert logs[k]==r['logs'][k] and row==r['models'][k]
            stat=indicators(*lanes(fd/(k+'.json'),row,raw[k]))
            codes=stat['safety'].astype(np.int8)+2*stat['timeout'].astype(np.int8)
            assert (codes<=2).all() and np.array_equal(codes==0,stat['clean'])
            z.append(codes)
        records.append(dict(**rec,logs=logs))
        keys.append(ix)
        y.append(np.stack(z,-1))
    slots=np.stack(keys)
    check_slots(slots)
    out=dict(records=records,order=list(ORDER),manifest=STAMP,totals=summary(records,list(ORDER)),
             tasks=list(TASKS),trials=102400,slots=37530,inputs=SOURCES,plan=PLAN)
    verify(out)
    for k in OLDER:
        assert out['totals'][k]==past[k]['totals'][k]
    return out,np.stack(y),slots

def effects(x):
    assert x.shape[-1]==7 and np.isfinite(x).all()
    s,p,m,r,P,M,R=np.moveaxis(x.astype(np.float64),-1,0)
    dif=(R-M,R-P,M-P)
    base=(r-m,r-p,m-p)
    out=dict(zip(PAIR,dif,strict=True))
    out.update(P_S=P-s,M_S=M-s,MR_S=R-s)
    for label,u,v in zip(PAIR,dif,base,strict=True):
        out[label+'_change']=u-v
    np.testing.assert_allclose(R-P,(R-M)+(M-P),atol=1.e-11,rtol=1.e-12)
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


def compare(y,slots,reps=5000):
    assert y.shape==(*slots.shape,7) and slots.shape[:2]==(5,5) and np.isin(y,[0,1,2]).all()
    rows=np.stack([(y==k).sum((0,2)) for k in range(3)])
    assert rows.shape==(3,5,7) and (rows.sum(0)==slots.size//5).all()
    pp=effects(rows[0].sum(0)*(100./slots.size))
    boot=effects(draw_by_task(y==0,slots,reps).mean(0))
    data=intervals(pp,boot,tuple(pp))
    assert data['family']==9
    for k,pieces in effects(rows).items():
        np.testing.assert_allclose(pieces.sum(0),0.,atol=1.e-10)
        item=data['items'][k]
        assert abs(item['pp']*slots.size*.01-pieces[0].sum())<1.e-9
        item['parts']=pieces.tolist()
        item['net']=float(pieces[0].sum())
    return dict(**data,counts=rows.tolist(),seed=SEED,reps=reps)

def run(root):
    report,y,ix=aligned(root)
    res=compare(y,ix)
    assert y.shape==(5,5,4096,7) and ix.size==report['trials']
    for i,k in enumerate(ORDER):
        for j,u in enumerate(('by_task','safety','timeout')):
            assert report['totals'][k][u]==np.array(res['counts'])[j,:,i].tolist()
    assert [res['items'][k]['net']-res['items'][k+'_change']['net'] for k in PAIR]==[56,131,75]
    return dict(**report,**res)

if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
