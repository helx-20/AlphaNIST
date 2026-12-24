"""Pair each refit schedule on the original fixed five-table suite, holding training seed fixed."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

from five_banks import BANKS
from five_development import audit,five_log,summary
from fixed_five import STAMP,TASKS,verify
from frequency_source import name_at,source
from global_suite import lanes
from grow_progress import same
from long69_source import key,device,source as original
from long69_report import analyze,simultaneous
from long_panel import indicators
from replica_metric import check_slots
from state_risk import digest


def plan(age):
    name_at(age)
    rules={}
    primary=[]
    for t in range(65000,age+1,1000):
        label='difference'+str(t//1000)
        terms={name_at(t):1,key('moreplain',t):-1}
        rules[label]=terms
        primary.append(label)
        if t>65000:
            rules['shift'+str(t//1000)]={**terms,name_at(65000):-1,key('moreplain',65000):1}
    return list(dict.fromkeys(k for a in rules.values() for k in a)),rules,primary


def linked(sources,age):
    seen={}
    first={}
    previous={}
    for t in range(65000,age+1,1000):
        for method,m in [('freq',name_at(t)),('moreplain',key('moreplain',t))]:
            a=sources[m]
            assert a['age']==t and seen.setdefault(a['sha'],t)==t
            for field in ('first','initial','parent'):
                assert first.setdefault(field,a[field])==a[field]
            assert a['entropy_on']==min(t,68000)-64000 and a['entropy_off']==max(0,t-68000)
            step=32000 if method=='freq' else 64000
            assert [v['at'] for v in a['changes']]==list(range(step,min((t-64000)*32,128000)+1,step))
            old=previous.get(method)
            if old is not None:
                assert a['pilot']==old['pilot'] and a['changes'][:len(old['changes'])]==old['changes']
            previous[method]=a


def collect(root,names,age):
    raw={m:(source if m.startswith('freq') else original)(root,m) for m in names}
    train={m:z for m,(_,z) in raw.items()}
    linked(train,age)
    records=[]
    slots=[]
    data={m:[] for m in names}
    models={m:(m,f) for m,(f,_) in raw.items()}
    for seed,stamp in BANKS.items():
        folder=root/'fiveBanks'/str(seed)
        assert digest(folder/'bank.pt')==stamp
        rec,batches,ids=audit(folder,seed,models)
        logs={}
        for m in names:
            a=rec['models'][m]
            assert a['sha']==train[m]['sha']
            logs[m]=five_log('original',m,seed,a,raw[m][0],train[m]['log'],folder)
            assert logs[m]['gpu']==device(m,seed)
            data[m].append(lanes(folder/(m+'.json'),a,batches[m]))
        records.append(dict(**rec,logs=logs))
        slots.append(ids)
    result=dict(machine='original',at=age,order=names,tasks=list(TASKS),trials=102400,slots=37530,
                manifest=STAMP,records=records,training=train,totals=summary(records,names))
    verify(result)
    receipts={}
    for t in range(65000,age+1,1000):
        m=key('moreplain',t)
        f=Path('long69'+m+'.json')
        same(result,json.loads(f.read_bytes()),[m])
        receipts[f.name]=digest(f)
    result['reused']=receipts
    cells=np.stack(slots)
    check_slots(cells)
    return result,{m:indicators(*np.stack(v,axis=1)) for m,v in data.items()},cells


def score(data,slots,age,reps):
    names,rules,labels=plan(age)
    assert list(data)==names
    z=analyze(data,slots,rules,reps,'frequency',age)
    for rows in z['pairs'].values():
        for t in range(66,age//1000+1):
            assert rows['shift'+str(t)]['net']==rows['difference'+str(t)]['net']-rows['difference65']['net']
    z['simultaneous']=simultaneous({m:d['clean'] for m,d in data.items()},slots,z['pairs']['clean'],labels,reps)
    return z


def run(root,age,reps=5000):
    result,values,slots=collect(root,plan(age)[0],age)
    z=score(values,slots,age,reps)
    for k,v in z['counts'].items():
        assert result['totals'][k]['success']==v['clean']
    return dict(**result,**z)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),allow_nan=False,separators=(',',':')))
