"""Verify the path, lanes, and cooldown match for each fixed-suite extension from 68k onward."""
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
from reach_source import ARMS,source,device,key,parse,digest
from replica_metric import check_slots


def prior(k,m,a):
    assert a in (k,k+1)
    return 'more'+m+str(a) if k==68 else key(k-4,m,a)


def record(k,m,a):
    key(k,m,a)
    return f'reach{k+5}{m}{a}.json'


def route(k,which,a):
    group={'pair':('plain','tree'),'pool':tuple(ARMS)}.get(which,(which,))
    assert all(m in ARMS for m in group)
    if len(group)>1:
        assert a==k+5
    spec={}
    for m in group:
        start=prior(k,m,k)
        past=prior(k,m,k+1)
        checkpoint=key(k,m,a)
        spec[m+'_start']={checkpoint:1,start:-1}
        spec[m+'_endpoint']={checkpoint:1,past:-1}
        if a>k+1:
            spec[m+'_adjacent']={checkpoint:1,key(k,m,a-1):-1}
        if a==k+5:
            before=key(k,m,k+4)
            spec[m+'_open']={before:1,start:-1}
            spec[m+'_change']={checkpoint:1,before:-1,past:-1,start:1}
            spec[m+'_late']={before:1,key(k,m,k+1):-1}
    if len(group)>1:
        spec['tree_plain']={key(k,'tree',a):1,key(k,'plain',a):-1}
        spec['tree_plain_previous']={prior(k,'tree',k+1):1,prior(k,'plain',k+1):-1}
        spec['tree_plain_change']={key(k,'tree',a):1,key(k,'plain',a):-1,
                                   prior(k,'tree',k+1):-1,prior(k,'plain',k+1):1}
        spec['tree_plain_open_change']={key(k,'tree',a-1):1,key(k,'plain',a-1):-1,
                                        prior(k,'tree',k):-1,prior(k,'plain',k):1}
    if which=='pool':
        for m in ('plain','tree'):
            new=key(k,m,a)
            flat=key(k,'flat',a)
            spec[m+'_uniform']={new:1,flat:-1}
            spec[m+'_relative']={new:1,flat:-1,prior(k,m,k+1):-1,prior(k,'flat',k+1):1}
    names=list(dict.fromkeys(x for rule in spec.values() for x in rule))
    return group,names,spec


def check_names(k,which,a,train):
    group,names,_=route(k,which,a)
    assert list(train)==names and len(set(z['sha'] for z in train.values()))==len(names)
    stream=None
    for m in group:
        start=train[prior(k,m,k)]
        past=train[prior(k,m,k+1)]
        assert start['age']==1000*k and start['entropy_on']==4000 and start['entropy_off']==0
        assert past['age']==1000*(k+1) and past['entropy_off']==1000 and past['parent']==start['parent']
        for b in range(k+1,a+1):
            name=key(k,m,b)
            if name not in train:
                continue
            x=train[name]
            assert x['age']==1000*b and x['parent']==start['sha']
            assert x['entropy_on']==min(b-k,4)*1000 and x['entropy_off']==1000*int(b==k+5)
            u=[r[0] for r in x['first']]
            assert len(u)==len(set(u))==2 and (stream is None or stream==u)
            stream=u


def refs(k,which,a,names):
    inputs={}
    for name in names:
        if name.startswith('more'):
            f='long69'+name+'.json'
        else:
            phase,m,b=parse(name)
            if phase==k and m==which and b==a:
                continue
            f=record(phase,m,b)
        inputs[name]=f
    return inputs


def collect(root,k,which,a):
    group,names,rules=route(k,which,a)
    src={n:(old if n.startswith('more') else source)(root,n) for n in names}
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
            assert logs[m]['gpu']==(old_device if m.startswith('more') else device)(m,seed)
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
    clean=result['pairs']['clean']
    if a==k+5:
        for m in group:
            assert clean[m+'_endpoint']['net']==clean[m+'_open']['net']+clean[m+'_change']['net']
        if len(group)>1:
            for metric,rows in result['pairs'].items():
                for field in ('net','by_task','by_bank'):
                    dif=lambda a,b:np.subtract(rows[a][field],rows[b][field])
                    np.testing.assert_array_equal(rows['tree_plain_change'][field],dif('tree_plain','tree_plain_previous'))
                    np.testing.assert_array_equal(rows['tree_plain_change'][field],dif('tree_endpoint','plain_endpoint'))
                    np.testing.assert_array_equal(rows['tree_plain_open_change'][field],dif('tree_open','plain_open'))
            data={m:v['clean'] for m,v in panel.items()}
            kinds=['endpoint','open']+(['uniform'] if which=='pool' else [])
            for kind in kinds:
                selected=group if kind!='uniform' else group[:2]
                labels=[m+'_'+kind for m in selected]
                result['simultaneous'][kind]=simultaneous(data,slots,clean,labels,reps)
    return dict(**d,**result,group=list(group),inputs=inputs)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],int(sys.argv[4])),
                     indent=2,allow_nan=False))
