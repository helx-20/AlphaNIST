"""Compare matched 72k restarts at 73k before exposure and 76k after two additional refits."""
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
from steady_source import source as standard,device as std_device
from long69_report import analyze
from long_panel import indicators
from rapid_source import AGES,source,device,key,digest
from reach_random import units,compare
from replica_metric import check_slots


def regular(a):
    assert a in AGES
    return f's76plain{a}'


def plan(a):
    assert a in AGES
    rules={'before':{key(73):1,regular(73):-1}}
    if a==76:
        rules.update(endpoint={key(76):1,regular(76):-1},
                     shift={key(76):1,regular(76):-1,key(73):-1,regular(73):1})
    return list(dict.fromkeys(n for v in rules.values() for n in v)),rules


def validate(a,train):
    names,rules=plan(a)
    assert list(train)==names and len(set(x['sha'] for x in train.values()))==len(names)
    ref=train[regular(73)]
    for k in ('parent','receipt','first'):
        assert all(x[k]==ref[k] for x in train.values())
    for i in AGES:
        if i>a:
            continue
        for fast,name in [(True,key(i)),(False,regular(i))]:
            r=train[name]
            assert r['age']==i*1000 and r['entropy_on']==1000*(i-72) and not r['entropy_off']
            step=32000 if fast else 64000
            assert [x['at'] for x in r['changes']]==list(range(step,(i-72)*32000+1,step))
            base=train[key(73) if fast else regular(73)]
            assert r['pilot']==base['pilot'] and r['changes'][:len(base['changes'])]==base['changes']
            assert r['initial']==base['initial']
    assert ref['pilot']!=train[key(73)]['pilot']
    return rules


def random_state(src):
    cases=[]
    for name in [key(73),regular(73)]:
        path,x=src[name]
        log=path.parent/'record.json'
        assert digest(log)==x['release']
        rec=json.loads(log.read_bytes())
        assert rec['first']==x['first'] and rec['initial']==x['initial']
        cases.append(units(rec,74))
    result=[]
    for f,s in zip(*cases,strict=True):
        v=compare(f,s)
        assert v['uniform'] and v['slots'] and v['weights']
        v.update(first_rng=f['before'][0]==s['before'][0],first_after=f['after'][0]==s['after'][0],
                 links=[z['contiguous'] for z in (f,s)],endpoints=[z['last'] for z in (f,s)])
        result.append(v)
    return result


def collect(root,a):
    names,rules=plan(a)
    src={n:(source if n.startswith('rapid') else standard)(root,n) for n in names}
    train={n:d for n,(_,d) in src.items()}
    assert validate(a,train)==rules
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
            assert logs[m]['gpu']==(device if m.startswith('rapid') else std_device)(m,seed)
            data[m].append(lanes(folder/(m+'.json'),row,raw[m]))
        records.append(dict(**rec,logs=logs))
        slots.append(slot)
    d=dict(machine='original',start=72,at=a*1000,first_rollout=random_state(src),order=names,tasks=list(TASKS),trials=102400,slots=37530,
           manifest=STAMP,records=records,training=train,totals=summary(records,names))
    verify(d)
    sources={}
    for i in AGES:
        if i>a:
            continue
        m=regular(i)
        f=f'steady76plain{i}.json'
        path=Path(f)
        same(d,json.loads(path.read_bytes()),[m])
        sources[f]=digest(path)
    if a==76:
        path=Path('rapidPair73.json')
        paired=json.loads(path.read_bytes())
        same(d,paired,[key(73),regular(73)])
        assert paired['first_rollout']==d['first_rollout']
        sources[path.name]=digest(path)
    panel={m:indicators(*np.stack(v,axis=1)) for m,v in data.items()}
    slots=np.stack(slots)
    check_slots(slots)
    return d,panel,slots,sources,rules


def run(root,a,reps=5000):
    d,panel,slots,inputs,rules=collect(root,a)
    result=analyze(panel,slots,rules,reps,'rapid',a*1000)
    assert all(d['totals'][m]['success']==v['clean'] for m,v in result['counts'].items())
    return dict(**d,**result,group='rapid',inputs=inputs)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),
                     indent=2,allow_nan=False))
