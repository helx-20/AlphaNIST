"""Pair only open-entropy checkpoints at matched ages on the five fixed evaluation banks."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

from five_banks import BANKS
from five_development import audit,five_log,summary
from fixed_five import STAMP,TASKS,verify
from global_suite import lanes
from grow_progress import same
from reach_source import source as old,device as old_device
from long69_report import analyze
from long_panel import indicators
from steady_source import ARMS,source,device,key,parse,digest
from replica_metric import check_slots


def prior(k,m):
    return f'r73{m}72' if k==72 else key(k-4,m,k)


def route(k,m,a):
    new=key(k,m,a)
    old=prior(k,m)
    rules={m+'_start':{new:1,old:-1}}
    if a>k+1:
        rules[m+'_adjacent']={new:1,key(k,m,a-1):-1}
    names=list(dict.fromkeys(x for rule in rules.values() for x in rule))
    return (m,),names,rules


def check_names(k,m,a,train):
    _,names,_=route(k,m,a)
    assert list(train)==names and len(set(z['sha'] for z in train.values()))==len(names)
    start=train[prior(k,m)]
    assert start['age']==1000*k and start['entropy_on']==4000 and start['entropy_off']==0
    stream=None
    for b in range(k+1,a+1):
        name=key(k,m,b)
        if name not in train:
            continue
        x=train[name]
        assert x['age']==1000*b and x['parent']==start['sha']
        assert x['entropy_on']==(b-k)*1000 and x['entropy_off']==0
        u=[r[0] for r in x['first']]
        assert len(u)==len(set(u))==2 and (stream is None or stream==u)
        stream=u


def refs(k,m,a,names):
    paths={prior(k,m):f'reach73{m}72.json' if k==72 else f'steady{k}{m}{k}.json'}
    if a>k+1:
        paths[key(k,m,a-1)]=f'steady{k+4}{m}{a-1}.json'
    assert set(paths)==set(names)-{key(k,m,a)}
    return paths


def collect(root,k,which,a):
    group,names,rules=route(k,which,a)
    src={n:(old if n.startswith('r') else source)(root,n) for n in names}
    train={n:d for n,(_,d) in src.items()}
    check_names(k,which,a,train)
    records=[]
    slots=[]
    data={n:[] for n in names}
    models={n:(n,path) for n,(path,_) in src.items()}
    for seed,stamp in BANKS.items():
        folder=root/'fiveBanks'/str(seed)
        assert digest(folder/'bank.pt')==stamp
        rec,raw,slot=audit(folder,seed,models)
        logs={}
        for m in names:
            row=rec['models'][m]
            assert row['sha']==train[m]['sha']
            logs[m]=five_log('original',m,seed,row,src[m][0],train[m]['log'],folder)
            assert logs[m]['gpu']==(old_device if m.startswith('r') else device)(m,seed)
            data[m].append(lanes(folder/(m+'.json'),row,raw[m]))
        records.append(dict(**rec,logs=logs))
        slots.append(slot)
    d=dict(machine='original',start=k,at=a*1000,order=names,tasks=list(TASKS),trials=102400,slots=37530,
           manifest=STAMP,records=records,training=train,totals=summary(records,names))
    verify(d)
    sources={}
    for m,f in refs(k,which,a,names).items():
        path=Path(f)
        same(d,json.loads(path.read_bytes()),[m])
        sources[f]=digest(path)
    panel={m:indicators(*np.stack(v,axis=1)) for m,v in data.items()}
    slots=np.stack(slots)
    check_slots(slots)
    return d,panel,slots,sources,rules,group


def run(root,k,which,a,reps=5000):
    d,panel,slots,inputs,rules,group=collect(root,k,which,a)
    result=analyze(panel,slots,rules,reps,'reach',a*1000)
    assert all(d['totals'][m]['success']==v['clean'] for m,v in result['counts'].items())
    return dict(**d,**result,group=list(group),inputs=inputs)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],int(sys.argv[4])),
                     indent=2,allow_nan=False))
