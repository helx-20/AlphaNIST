"""Substitute either all eight learned scales, or just scale four. Diagnostic only."""
import json,sys
from pathlib import Path
import numpy as np
import torch
import native_cross as hybrid
from native_cross import CASES,P,Q,old,new,digest,CARDS,BANKS,SEEDS,HERE
from native_panel import (TASKS,STAMP,verify,released,summarize,classes,audit,check_slots,lanes,summary,
                          five_log,draw_by_task,intervals)

ORDER=(P,Q,'crossoldall114','crossnewall114','crossoldfour114','crossnewfour114')
# The generator is grouped by network, the contrasts by substituted dimension.
assert set(ORDER[2:])==set(CASES)
for name,base,other,components in zip(ORDER[2:],(P,Q,P,Q),(Q,P,Q,P),
                                     (tuple(range(8)),)*2+((3,),)*2,strict=True):
    assert CASES[name]==(base,other,components)
NAMES=('total','all_first','all_last','all_avg','all_rest','all_interaction',
       'four_first','four_last','four_avg','four_rest','four_interaction','gap')
SEED=140002


def project(p):
    """p has trial-wise success indicators, rates or bootstrap estimates in the last axis."""
    base,end,old_all,new_all,old_four,new_four=np.moveaxis(np.asarray(p,dtype=float),-1,0)
    total=end-base
    columns=[total]
    for early,late in ((old_all,new_all),(old_four,new_four)):
        first=early-base
        last=end-late
        average=.5*(first+last)
        rest=.5*((end-early)+(late-base))
        assert np.allclose(average+rest,total,rtol=0,atol=1.e-11)
        columns.extend([first,last,average,rest,last-first])
    columns.append(columns[3]-columns[8])
    return np.stack(columns,axis=-1)


def estimate(y,slots,draws=5000):
    assert y.shape==(*slots.shape,6) and slots.ndim==3 and slots.shape[:2]==(5,5)
    assert np.isin(y,range(4)).all()
    ok=y==0
    boot=draw_by_task(ok.astype(np.int8),slots,draws,SEED).mean(0)
    delta=project(ok)
    v=delta.mean((0,1,2))*100
    assert np.allclose(v,project(ok.mean((0,1,2)))*100)
    d=dict(zip(NAMES,v,strict=True))
    b=dict(zip(NAMES,project(boot).T,strict=True))
    return dict(seed=SEED,draws=draws,**intervals(d,b,NAMES))


def detail(y):
    assert y.shape==(5,5,4096,6) and np.isin(y,range(4)).all()
    cols={'total':(0,1),'all_first':(0,2),'all_last':(3,1),'four_first':(0,4),'four_last':(5,1)}
    pairs={k:summarize(y[...,i],y[...,j]) for k,(i,j) in cols.items()}
    # First axis of the per-task counts is ordered as in NAMES, last axis is outcome type.
    sub=project(np.stack([y==k for k in range(4)],-2).sum((0,2))).transpose(0,2,1)
    assert sub.shape==(5,12,4) and np.all(sub.sum(2)==0)
    whole=sub.sum(0)
    for k,r in pairs.items():
        i=NAMES.index(k)
        assert np.array_equal(whole[i],r['change'])
        assert np.array_equal(sub[:,i],[r['by_task'][n]['change'] for n in TASKS])
    return dict(pairs=pairs,whole=dict(zip(NAMES,whole.tolist(),strict=True)),by_task=sub.tolist())


def main(root):
    src=HERE/'point140gdna114.json'
    previous=json.loads(src.read_bytes())
    assert previous['at']==114000 and previous['arm']=='gdna'
    assert previous['order'][1::2]==[P,Q] and previous['totals'][P]['success']==102138
    paths={}
    records={}
    for k in ORDER:
        code=old if k==P else new if k==Q else hybrid
        f=code.metadata(k)
        rec=code.make(root,k)
        assert rec==released(f)
        paths[k]=(k,code.endpoint(root,k))
        records[k]=(digest(f),rec['sha'])
        if k in (P,Q): assert previous['evidence'][k]==digest(f)
    rows=[]
    keys=[]
    y=np.empty((5,5,4096,6),dtype=np.int8)
    for j,seed in enumerate(SEEDS):
        folder=root/'fiveBanks'/str(seed)
        assert digest(folder/'bank.pt')==BANKS[seed]
        rec,raw,slots=audit(folder,seed,paths)
        keys.append(slots)
        logs={}
        for i,(name,(_,path)) in enumerate(paths.items()):
            ref=rec['models'][name]
            h,sha=records[name]
            assert ref['sha']==sha
            logs[name]=five_log('original',name,seed,ref,path,h,folder)
            assert logs[name]['gpu']==CARDS[j]
            f=folder/(name+'.json')
            lanes(f,ref,raw[name])
            if name in (P,Q):
                r=previous['records'][j]
                assert r['models'][name]==ref and r['logs'][name]==logs[name]
            trials=json.loads(f.read_bytes())['trials']
            assert len(trials)==8
            assert all(t['initial']==rec['initial'][i] and t['factor']==.9 and t['seed']==seed+i and
                       t['lane']==list(range(2560)) and not t['excluded'] for i,t in enumerate(trials))
            sig=[(t['slots'],t['flags'],t['task']) for t in trials]
            if i==0: standard=sig
            assert sig==standard
            out=np.asarray([t['outcome'] for t in trials])
            assert out.shape==(8,2560,5)
            y[j,...,i]=classes(out.reshape(-1,5)).reshape(8,5,512).transpose(1,0,2).reshape(5,4096)
        rows.append(dict(**rec,logs=logs))
    key=np.stack(keys)
    check_slots(key)
    data=dict(machine='original',diagnostic_only=True,order=list(ORDER),tasks=list(TASKS),records=rows,
              source=digest(src),manifest=STAMP,trials=key.size,slots=37530,evidence=records,
              totals=summary(rows,list(ORDER)))
    assert verify(data)==verify(previous)
    for i,name in enumerate(ORDER):
        assert np.array_equal((y[...,i]==0).sum((0,2)),data['totals'][name]['by_task'])
        if name in (P,Q): assert data['totals'][name]==previous['totals'][name]
    x=estimate(y,key)
    r=detail(y)
    assert r['pairs']['total']==previous['detail']['h']
    for k in NAMES:
        assert abs(x['items'][k]['pp']*1024-r['whole'][k][0])<1.e-7
    return dict(**data,**x,**r,columns=NAMES,classes=['success','force','other','timeout'])


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(main(Path(sys.argv[1])),indent=2,allow_nan=False))
