"""One immutable suite for each released 55k through 59k policy and official continuation."""
from pathlib import Path
import json
import sys

import numpy as np
import torch

from adaptive_compare import get
from five_banks import BANKS,OFFICIAL
from five_development import audit,five_log,summary
from fixed_five import STAMP,TASKS,verify
from pool_publish import ARMS,MILESTONES,lookup
from search_scoring import batch
from slowdown import outcomes
from state_risk import digest


def key(arm,age):
    assert age in MILESTONES and arm in (*ARMS,'adaptive')
    return arm+str(age//1000)


def source(root,name):
    arm,age=next(((a,t) for a in (*ARMS,'adaptive') for t in MILESTONES if key(a,t)==name),(None,None))
    assert arm and age
    if arm=='adaptive':
        path,sha,log=get(age)
        assert path.name==f'model_{age}.pt'
        return path,dict(sha=sha,log=log,parent=OFFICIAL,age=age)
    model,d=lookup(root,arm,age)
    assert model.name==f'model_{age}.pt' and d['parent']==OFFICIAL
    assert d['age']==age and d['arm']==('tree' if arm.endswith('tree') else 'control')
    assert d['entropy_on']==min(4000,age-54000) and d['entropy_off']==max(0,age-58000)
    assert d['ticks']==(age-54000)*32 and not d['solver_faults']
    return model,dict(sha=d['model']['sha'],log=d['log'],parent=d['parent'],age=age,
                      release=digest(model.parent/'record.json'),lr=d['lr'],
                      entropy_on=d['entropy_on'],entropy_off=d['entropy_off'],
                      training=d['training'],refresh=d['refresh'])


def job(root,host,name,seed):
    assert host=='original' and seed in BANKS
    folder=root/'fiveBanks'/str(seed)
    assert not any((folder/(name+t)).exists() for t in ('.json','-summary.json'))
    assert digest(folder/'bank.pt')==BANKS[seed]
    path,record=source(root,name)
    return folder,path,record['sha'],record['log'],BANKS[seed]


def lanes(path,rec,raw):
    assert digest(path)==rec['record']
    rows=json.loads(path.read_bytes())['trials']
    assert all(x['task']==[x['names'].index(t) for t in TASKS for _ in range(512)] for x in rows)
    length=np.array([x['length'] for x in rows])
    status,_=outcomes(np.array([x['outcome'] for x in rows]),length)
    y,t=batch(status),batch(length)
    assert np.array_equal(y==0,raw)
    for i,k in enumerate(('by_task','safety','timeout')):
        assert (y==i).sum(1).tolist()==rec[k]
    for cut in (100,200,350,375):
        assert ((y==0)&(t<=cut)).sum(1).tolist()==rec['completed_by'][str(cut)]
    return np.stack((y,t))


def run(root,age,arms=ARMS):
    assert tuple(arms) in (ARMS[:2],ARMS[2:],ARMS) and age in MILESTONES
    names=(*arms,'adaptive')
    order=[key(a,age) for a in names]
    sources={m:source(root,m) for m in order}
    models={m:(m,z[0]) for m,z in sources.items()}
    training={m:z[1] for m,z in sources.items()}
    records=[]
    slots=[]
    panel={m:[] for m in order}
    for seed,sha in BANKS.items():
        folder=root/'fiveBanks'/str(seed)
        assert digest(folder/'bank.pt')==sha
        row,raw,ix=audit(folder,seed,models)
        assert row['bank']==sha and row['seed']==seed
        logs={}
        for m in order:
            rec=row['models'][m]
            assert rec['sha']==training[m]['sha']
            logs[m]=five_log('original',m,seed,rec,sources[m][0],training[m]['log'],folder)
            panel[m].append(lanes(folder/(m+'.json'),rec,raw[m]))
        records.append(dict(**row,logs=logs))
        slots.append(ix)
    result=dict(machine='original',at=age,parent=OFFICIAL,order=order,tasks=list(TASKS),
                trials=102400,slots=37530,manifest=STAMP,records=records,
                training=training,totals=summary(records,order))
    verify(result)
    return result,{a:np.stack(panel[m],axis=1) for a,m in zip(names,order,strict=True)},np.stack(slots)


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    if len(sys.argv)==5:
        print(*job(root,sys.argv[2],sys.argv[3],int(sys.argv[4])))
    else:
        assert len(sys.argv)==3
        print(json.dumps(run(root,int(sys.argv[2]))[0],indent=2,allow_nan=False))
