"""Five fixed original banks for one continuous official PPO run, with endpoint inference."""
from pathlib import Path
import sys, json
import numpy as np
import torch
from clean_pair import classes
from stride_report import (read as prior_source, verify, STAMP, TASKS, audit, five_log, summary,
                           lanes, indicators, check_slots, BANKS)
from summit_source import source, device, digest, HERE, key
from probe_stats import intervals
from pick_end_compare import draw_by_task

PRIOR='091ed229c099a74f433afd5f14fa9d47dfe08224d665ad6b5da0f486a1068e6c'
BASE='a97ppo97'
SEED=138120
PLAN=(97,100,105,110,113,115,120)
JOINT=((100,97),(120,100),(120,97))


def difference(y,x):
    assert x.shape==y.shape and x.dtype==y.dtype==np.bool_
    d=y.astype(np.int8)-x
    return dict(gain=int((d>0).sum()),loss=int((d<0).sum()),net=int(d.sum()),
                task_delta=d.sum((0,2)).tolist(),bank_delta=d.sum((1,2)).tolist())


def estimate(obs,slots,reps=5000):
    assert slots.ndim==3 and slots.shape[:2]==(5,5) and set(obs)=={97,100,120}
    d={}
    delta=[]
    for a,b in JOINT:
        k=f'{a}_{b}'
        d[k]=difference(obs[a],obs[b])
        delta.append(obs[a].astype(np.int8)-obs[b])
    y=np.stack(delta,axis=-1)
    assert np.array_equal(y[...,2],y[...,0]+y[...,1])
    points=dict(zip(d,y.mean((0,1,2))*100.,strict=True))
    draws=draw_by_task(y,slots,reps,SEED).mean(0)
    np.testing.assert_allclose(draws[:,0]+draws[:,1],draws[:,2],atol=1e-12)
    return dict(seed=SEED,draws=reps,detail=d,
                **intervals(points,dict(zip(d,draws.T,strict=True)),list(d)))


def models(root,at):
    assert at in PLAN[1:]
    src={BASE:prior_source(root,BASE)}
    for a in ([100,120] if at==120 else [at]):
        n=key(97,a)
        src[n]=source(root,n)
        rec=src[n][1]
        assert rec['parent']==src[BASE][1]['sha'] and rec['age']==a*1000
        assert rec['entropy_on']==(a-97)*1000 and rec['entropy_off']==0
        assert rec['total']['steps']==262144000*(a-97)
    return src


def run(root,at):
    ref=HERE/'stride97ppo97.json'
    assert digest(ref)==PRIOR
    old=json.loads(ref.read_bytes())
    verify(old)
    assert old['totals'][BASE]['success']==101110
    src=models(root,at)
    assert src[BASE][1]==old['training'][BASE]
    paths={n:(n,path) for n,(path,_) in src.items()}
    data={n:[] for n in paths}
    records,slots=[],[]
    for j,(seed,h) in enumerate(BANKS.items()):
        folder=root/'fiveBanks'/str(seed)
        assert digest(folder/'bank.pt')==h
        rec,raw,index=audit(folder,seed,paths)
        assert rec['models'][BASE]==old['records'][j]['models'][BASE]
        logs={}
        for n,(path,item) in src.items():
            row=rec['models'][n]
            assert row['sha']==item['sha']
            logs[n]=five_log('original',n,seed,row,path,item['log'],folder)
            if n!=BASE:
                assert logs[n]['gpu']==device(n,seed)
            assert logs[n]['gpu']==j%2
            data[n].append(lanes(folder/(n+'.json'),row,raw[n]))
        assert logs[BASE]==old['records'][j]['logs'][BASE]
        records.append(dict(**rec,logs=logs))
        slots.append(index)
    slots=np.stack(slots)
    check_slots(slots)
    d=dict(machine='original',prior=PRIOR,at=at*1000,order=list(paths),tasks=list(TASKS),
           trials=slots.size,slots=37530,manifest=STAMP,records=records,totals=summary(records,list(paths)),
           training={n:v[1] for n,v in src.items()})
    assert verify(d)==verify(old) and d['totals'][BASE]==old['totals'][BASE]
    outcomes={}
    for n,v in data.items():
        panel=indicators(*np.stack(v,axis=1))
        counts=[]
        for j,s in enumerate(BANKS):
            f=root/'fiveBanks'/str(s)/(n+'.json')
            assert digest(f)==records[j]['models'][n]['record']
            z=np.asarray([y['outcome'] for y in json.loads(f.read_bytes())['trials']])
            c=classes(z.reshape(-1,5)).reshape(8,5,512).transpose(1,0,2).reshape(5,4096)
            assert np.array_equal(c==0,panel['clean'][j])
            assert np.array_equal(c==3,panel['timeout'][j])
            counts.append([np.bincount(x,minlength=4) for x in c])
        a=np.sum(counts,axis=0)
        assert np.all(a.sum(1)==20480) and a[:,0].sum()==d['totals'][n]['success']
        d.setdefault('causes',{})[n]=a.tolist()
        outcomes[src[n][1]['age']//1000]=panel['clean'].astype(bool)
    d['pair']=difference(outcomes[at],outcomes[97])
    if at==120:
        d['endpoint']=estimate(outcomes,slots)
        assert d['endpoint']['detail']['120_97']==d['pair']
    return d


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))
