"""Continue the original 84k baseline with an unchanged training stream across 88k."""
import json
from pathlib import Path
import sys
import torch
import numpy as np

import steady_source as policy
import dense_source as start
from steady_report import route,check_names
from five_banks import BANKS
from five_development import audit,five_log,summary
from global_suite import lanes
from fixed_five import STAMP,TASKS,verify
from grow_progress import same
from long_panel import indicators
from replica_metric import check_slots
from long69_report import analyze

SHARED=start.key(84,'plain',88)
ALIAS=policy.key(84,'plain',88)


def resolve(a):
    assert type(a) is int and 89<=a<=92
    groups,names,rules=route(88,'plain',a)
    def actual(x):
        return SHARED if x==ALIAS else x
    rules={code:{actual(k):c for k,c in co.items()} for code,co in rules.items()}
    names=[actual(k) for k in names]
    refs={SHARED:'densePoint88.json'}
    if a>89:
        refs[names[-1]]=f'steady92plain{a-1}.json'
    assert set(refs)==set(names[1:]) and names[0]==policy.key(88,'plain',a)
    return groups,names,rules,refs


def verify_start(root,path,x,alias=ALIAS):
    aux,info=policy.source(root,alias)
    assert path==aux and x['dataset']=='plain' and x['copies'] is None
    for k,v in info.items():
        assert x[k]==v,k


def run(root,a,reps=5000):
    groups,names,rules,refs=resolve(a)
    codes={k:(start if k==SHARED else policy) for k in names}
    src={k:codes[k].source(root,k) for k in names}
    verify_start(root,*src[SHARED])
    train={k:z for k,(_,z) in src.items()}
    check_names(88,'plain',a,{(ALIAS if k==SHARED else k):v for k,v in train.items()})
    records=[]
    slots=[]
    data={k:[] for k in names}
    models={k:(k,path) for k,(path,_) in src.items()}
    for seed,stamp in BANKS.items():
        folder=root/'fiveBanks'/str(seed)
        assert policy.digest(folder/'bank.pt')==stamp
        rec,raw,slot=audit(folder,seed,models)
        logs={}
        for k in names:
            row=rec['models'][k]
            assert row['sha']==train[k]['sha']
            logs[k]=five_log('original',k,seed,row,src[k][0],train[k]['log'],folder)
            assert logs[k]['gpu']==codes[k].device(k,seed)
            data[k].append(lanes(folder/(k+'.json'),row,raw[k]))
        records.append(dict(**rec,logs=logs))
        slots.append(slot)
    d=dict(machine='original',start=88,at=a*1000,order=names,tasks=list(TASKS),trials=102400,
           slots=37530,manifest=STAMP,records=records,training=train,totals=summary(records,names))
    verify(d)
    inputs={}
    for k,f in refs.items():
        p=Path(f)
        assert policy.digest(p)==policy.digest(policy.HERE/f)
        same(d,json.loads(p.read_bytes()),[k])
        inputs[f]=policy.digest(p)
    panel={k:indicators(*np.stack(v,axis=1)) for k,v in data.items()}
    slots=np.stack(slots)
    check_slots(slots)
    result=analyze(panel,slots,rules,reps,'reach',a*1000)
    assert all(d['totals'][k]['success']==v['clean'] for k,v in result['counts'].items())
    return dict(**d,**result,group=list(groups),inputs=inputs)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))
