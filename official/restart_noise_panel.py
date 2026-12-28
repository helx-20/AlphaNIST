"""Two-way paired inference diagnostics from existing source and fresh crossover runs."""
from pathlib import Path
import sys,json
import numpy as np
import torch
import dense_scale
from dense_scale_panel import (reference,read,GRID,audit,lanes,summary,five_log,
                               STAMP,TASKS,verify,check_slots,indicators)
from restart_noise import (origins,make,metadata,digest,endpoint,PLAN,PAST,CELLS,
                           NAMES,CARDS,BANKS,SEEDS,HERE)
from dense_compare import draw_by_task,SEED
from probe_stats import intervals

NATIVE=(NAMES[0],'x97nr88','x97ns84',NAMES[1])
COOL=('g78r3','x97cr88','x97cs84','u97backmild88')
NAMES8=(*NATIVE,*COOL)
SCALES=('native','cool')
OLDER=(*NAMES,COOL[0],COOL[-1])

def models(root):
    prev=[read(Path(f),h) for f,h in PAST.items()]
    small,normal=prev
    for d in prev:
        verify(d)
    paths={}
    for k,(path,rec) in zip(NAMES,origins(root),strict=True):
        assert normal['training'][k]==rec
        paths[k]=(path,rec['sha'],rec['log'])
    path,h,_,_=reference(root)
    paths[COOL[0]]=(path,h,GRID)
    k=COOL[3]
    meta=dense_scale.metadata(k)
    sig=small['files'][meta.name]
    d=read(meta,sig)
    assert dense_scale.make(root,'backmild',False)==d
    paths[k]=(dense_scale.endpoint(root,k),d['models'][k]['sha'],sig)
    file=metadata(NATIVE[1])
    new=read(file,digest(file))
    assert make(root,'both',False)==new and list(new['models'])==list(CELLS)
    for k in CELLS:
        paths[k]=(endpoint(root,k),new['models'][k]['sha'],digest(file))
    assert set(paths)==set(NAMES8) and len({p[1] for p in paths.values()})==8
    assert all(digest(p)==sha for p,sha,h in paths.values())
    return paths,{k:(normal if k in NAMES else small) for k in OLDER},file

def aligned(root):
    paths,past,file=models(root)
    records,keys,y=[],[],[]
    for i,(s,h) in enumerate(BANKS.items()):
        fd=root/'fiveBanks'/str(s)
        assert s==SEEDS[i] and digest(fd/'bank.pt')==h
        rec,raw,ix=audit(fd,s,{k:(k,paths[k][0]) for k in NAMES8})
        logs={}
        z=[]
        for k in NAMES8:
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
    out=dict(records=records,order=list(NAMES8),manifest=STAMP,totals=summary(records,list(NAMES8)),
             tasks=list(TASKS),trials=102400,slots=37530,inputs={**PAST,file.name:digest(file)},plan=PLAN)
    verify(out)
    for k in OLDER:
        assert out['totals'][k]==past[k]['totals'][k]
    return out,np.stack(y),slots

def effects(x):
    assert x.shape[-1]==8 and np.isfinite(x).all()
    out={}
    for i,p in enumerate(SCALES):
        a,b,c,d=np.moveaxis(x[...,4*i:4*i+4].astype(np.float64),-1,0)
        u,v=b-a,d-c
        s,t=c-a,d-b
        out[p+'_mean0']=u
        out[p+'_mean1']=v
        out[p+'_noise0']=s
        out[p+'_noise1']=t
        out[p+'_mean']=(u+v)/2
        out[p+'_noise']=(s+t)/2
        out[p+'_interaction']=v-u
        np.testing.assert_allclose(t-s,v-u,atol=1.e-10,rtol=0)
        np.testing.assert_allclose((u+v+s+t)/2,d-a,atol=1.e-10,rtol=0)
    return out

def compare(y,slots,reps=5000):
    assert y.shape==(*slots.shape,8) and slots.shape[:2]==(5,5) and np.isin(y,[0,1,2]).all()
    rows=np.stack([(y==k).sum((0,2)) for k in range(3)])
    assert rows.shape==(3,5,8) and (rows.sum(0)==slots.size//5).all()
    pp=effects(rows[0].sum(0)*(100./slots.size))
    boot=effects(draw_by_task(y==0,slots,reps).mean(0))
    data=intervals(pp,boot,tuple(pp))
    assert data['family']==14
    for k,pieces in effects(rows).items():
        np.testing.assert_allclose(pieces.sum(0),0.,atol=1.e-10)
        item=data['items'][k]
        assert abs(item['pp']*slots.size*.01-pieces[0].sum())<1.e-9
        item['parts']=pieces.tolist()
        item['net']=float(pieces[0].sum())
    data['passes']={p:all(data['items'][p+'_mean'+i]['direction']=='positive' for i in '01') for p in SCALES}
    return dict(**data,counts=rows.tolist(),seed=SEED,reps=reps)

def run(root):
    report,y,ix=aligned(root)
    res=compare(y,ix)
    assert y.shape==(5,5,4096,8) and ix.size==report['trials']
    for i,k in enumerate(NAMES8):
        for j,u in enumerate(('by_task','safety','timeout')):
            assert report['totals'][k][u]==np.array(res['counts'])[j,:,i].tolist()
    for k,n in zip(SCALES,(94,157),strict=True):
        assert sum(res['items'][k+'_'+t]['net'] for t in ('mean','noise'))==n
    return dict(**report,**res)

if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
