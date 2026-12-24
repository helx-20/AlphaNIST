"""Pair fixed-suite successes for a full-entropy official extension and its two risk counterparts."""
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
from long69_source import source as old,device as old_device
from long69_report import analyze,simultaneous
from long_panel import indicators
from reach_source import key as risk_key,source as risk,parse as risk_parse,device as risk_device
from replica_metric import check_slots
from stride_source import key,parse,source,digest,device


def official(k,a):
    if a>k:
        return key(k,a)
    assert a in (k-1,k)
    return 'span'+str(a) if k==69 else key(k-4,a)


def risk_start(k,m):
    return 'more'+m+str(k-1) if k==69 else risk_key(k-5,m,k-1)


def earlier(label):
    if label.startswith(('span','more')):
        return 'long69'+label+'.json'
    if label.startswith('r'):
        k,m,a=risk_parse(label)
        return f'reach{k+5}{m}{a}.json'
    k,a=parse(label)
    return f'stride{k+4}ppo{a}.json'


def route(k,mode,a):
    assert mode in ('ppo','cross')
    new=key(k,a)
    base=official(k,k)
    first=official(k,k-1)
    rules=dict(ppo_start={new:1,base:-1})
    if a>k+1:
        rules['ppo_adjacent']={new:1,key(k,a-1):-1}
    if a==k+3:
        rules['ppo_open']={new:1,first:-1}
    if mode=='cross':
        assert a in (k+3,k+4)
        for m in ('plain','tree'):
            q=risk_key(k-1,m,a)
            rules[m+'_level']={q:1,new:-1}
            if a==k+3:
                start=risk_start(k,m)
                rules[m+'_before']={start:1,first:-1}
                rules[m+'_gain']={q:1,start:-1}
                rules[m+'_change']={q:1,start:-1,new:-1,first:1}
            else:
                before=risk_key(k-1,m,a-1)
                prev=key(k,a-1)
                rules[m+'_before']={before:1,prev:-1}
                rules[m+'_cool']={q:1,before:-1}
                rules[m+'_change']={q:1,before:-1,new:-1,prev:1}
    names=list(dict.fromkeys(n for rule in rules.values() for n in rule))
    return names,rules


def read(root,name):
    if name.startswith(('span','more')):
        return old(root,name)
    if name.startswith('r'):
        return risk(root,name)
    return source(root,name)


def check_schedule(k,mode,a,training):
    names,rules=route(k,mode,a)
    assert names==list(training) and len({v['sha'] for v in training.values()})==len(names)
    base=training[official(k,k)]
    assert base['age']==k*1000 and base['entropy_off']==0
    for label,item in training.items():
        assert item['entropy_off']==0 or (mode=='cross' and a==k+4 and label.startswith('r'))
        if label.startswith('a'):
            start,end=parse(label)
            assert end*1000==item['age'] and item['entropy_on']==(end-start)*1000
            if start==k:
                assert item['parent']==base['sha']
                assert item['receipt']==training[key(k,a)]['receipt']
        if label.startswith('r'):
            start,m,end=risk_parse(label)
            assert end*1000==item['age'] and item['entropy_off']==max(end-start-4,0)*1000
            if start==k-1:
                if a==k+3:
                    assert item['parent']==training[risk_start(k,m)]['sha']
                else:
                    assert item['parent']==training[risk_key(start,m,a-1)]['parent']
    return rules


def gpu(label,seed):
    if label.startswith(('span','more')):
        return old_device(label,seed)
    return (risk_device if label.startswith('r') else device)(label,seed)


def collect(root,k,mode,a):
    names,_=route(k,mode,a)
    src={n:read(root,n) for n in names}
    train={n:v for n,(_,v) in src.items()}
    rules=check_schedule(k,mode,a,train)
    data={n:[] for n in names}
    models={n:(n,p) for n,(p,_) in src.items()}
    slots=[]
    records=[]
    for seed,h in BANKS.items():
        folder=root/'fiveBanks'/str(seed)
        assert digest(folder/'bank.pt')==h
        rec,raw,slot=audit(folder,seed,models)
        logs={}
        for name in names:
            row=rec['models'][name]
            assert row['sha']==train[name]['sha']
            logs[name]=five_log('original',name,seed,row,src[name][0],train[name]['log'],folder)
            assert logs[name]['gpu']==gpu(name,seed)
            data[name].append(lanes(folder/(name+'.json'),row,raw[name]))
        records.append(dict(**rec,logs=logs))
        slots.append(slot)
    report=dict(machine='original',start=k,at=a*1000,order=names,tasks=list(TASKS),trials=102400,
                slots=37530,manifest=STAMP,records=records,training=train,totals=summary(records,names))
    verify(report)
    inputs={}
    for name in names:
        if mode=='ppo' and name==key(k,a):
            continue
        p=Path(earlier(name))
        prior=json.loads(p.read_bytes())
        same(report,prior,[name])
        assert train[name]==prior['training'][name]
        inputs[p.name]=digest(p)
    slots=np.stack(slots)
    check_slots(slots)
    panel={m:indicators(*np.stack(v,axis=1)) for m,v in data.items()}
    return report,panel,slots,rules,inputs


def run(root,k,mode,a,reps=5000):
    d,panel,slots,rules,inputs=collect(root,k,mode,a)
    result=analyze(panel,slots,rules,reps,'stride',a*1000)
    assert all(d['totals'][m]['success']==v['clean'] for m,v in result['counts'].items())
    if mode=='cross':
        for rows in result['pairs'].values():
            for m in ('plain','tree'):
                for field in ('net','by_task','by_bank'):
                    diff=np.subtract(rows[m+'_level'][field],rows[m+'_before'][field])
                    np.testing.assert_array_equal(diff,rows[m+'_change'][field])
                    diff=np.subtract(rows[m+('_gain' if a==k+3 else '_cool')][field],
                                     rows['ppo_open' if a==k+3 else 'ppo_adjacent'][field])
                    np.testing.assert_array_equal(diff,rows[m+'_change'][field])
        data={m:z['clean'] for m,z in panel.items()}
        result['simultaneous']['level']=simultaneous(
            data,slots,result['pairs']['clean'],['plain_level','tree_level'],reps)
    return dict(**d,**result,group=mode,inputs=inputs)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],int(sys.argv[4])),
                     indent=2,allow_nan=False))
