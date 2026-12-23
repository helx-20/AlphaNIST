"""Evaluate the extension in a separate namespace and reconcile with both original curves."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from five_banks import BANKS
from five_development import audit,five_log,summary
from fixed_five import STAMP,TASKS,verify
from global_suite import source as original,lanes
from grow_source import PARENTS,AGES
from grow_transfer import lookup
from long_panel import indicators
from refresh_endpoint import compare
from state_risk import digest

METHODS=('growplain','growtree')
assert tuple(PARENTS)==METHODS


def label(m,age):
    assert m in METHODS and age in AGES
    return m+str(age//1000)


def old(m,k):
    assert m in METHODS and k in (58,59)
    return 'flow'+m[4:]+str(k)


def source(root,name):
    m,t=next(((m,t) for m in METHODS for t in AGES if label(m,t)==name),(None,None))
    assert m and t
    path,v=lookup(root,m,t)
    assert path.name==f'model_{t}.pt' and v['parent']==PARENTS[m]['actor']
    assert v['method']==m and v['arm']==('tree' if m=='growtree' else 'control')
    assert v['age']==t and v['ticks']==(t-58000)*32 and not v['solver_faults']
    assert v['entropy_on']==min(6000,t-58000) and v['entropy_off']==max(0,t-64000)
    assert [c['at'] for c in v['changes']]==[i*32 for i in (2000,4000,6000) if i<=t-58000]
    return path,dict(sha=v['model']['sha'],release=digest(path.parent/'record.json'),
                     **{k:v[k] for k in ('age','parent','method','log','initial','first','training',
                                       'pilot','changes','lr','entropy_on','entropy_off')})


def job(root,host,name,seed):
    assert host=='original' and seed in BANKS and any(name==label(m,t) for m in METHODS for t in AGES)
    folder=root/'fiveBanks'/str(seed)
    assert digest(folder/'bank.pt')==BANKS[seed]
    assert not any((folder/(name+t)).exists() for t in ('.json','-summary.json'))
    path,record=source(root,name)
    return folder,path,record['sha'],record['log'],BANKS[seed]


def reconcile(report,k,names):
    path=Path(f'global{k}both.json' if k<=59 else f'grow{k}.json')
    ref=json.loads(path.read_bytes())
    assert verify(report)==verify(ref) and ref['at']==1000*k
    for name in names:
        for field in ('training','totals'):
            assert report[field][name]==ref[field][name]
        for x,y in zip(report['records'],ref['records'],strict=True):
            for field in ('models','logs'):
                assert x[field][name]==y[field][name]
    return digest(path)


def matched(root,sources,age):
    order=list(sources)
    models={m:(m,z[0]) for m,z in sources.items()}
    training={m:z[1] for m,z in sources.items()}
    records=[]
    slots=[]
    panel={m:[] for m in order}
    for j,(seed,sha) in enumerate(BANKS.items()):
        folder=root/'fiveBanks'/str(seed)
        assert digest(folder/'bank.pt')==sha
        row,raw,ix=audit(folder,seed,models)
        assert row['bank']==sha and row['seed']==seed
        logs={}
        for m in order:
            rec=row['models'][m]
            assert rec['sha']==training[m]['sha']
            logs[m]=five_log('original',m,seed,rec,sources[m][0],training[m]['log'],folder)
            assert logs[m]['gpu']==(int('tree' in m) if j==0 else (j-1)%2)
            panel[m].append(lanes(folder/(m+'.json'),rec,raw[m]))
        records.append(dict(**row,logs=logs))
        slots.append(ix)
    result=dict(machine='original',at=age,order=order,tasks=list(TASKS),trials=102400,slots=37530,
                manifest=STAMP,records=records,training=training,totals=summary(records,order))
    verify(result)
    return result,{m:np.stack(panel[m],axis=1) for m in order},np.stack(slots)


def anchors(root):
    sources={old(m,k):original(root,old(m,k)) for k in (58,59) for m in METHODS}
    for m in METHODS:
        assert sources[old(m,58)][1]['sha']==PARENTS[m]['actor']
        assert sources[old(m,59)][1]['sha']!=PARENTS[m]['actor']
    return sources


def schedule(age):
    a,b=[label(m,age) for m in METHODS]
    pairs=[(a,b)]
    for m in METHODS:
        base=[old(m,58),old(m,59)]
        if age==65000:
            base.append(label(m,64000))
        pairs.extend((ref,label(m,age)) for ref in base)
    return pairs


def run(root,age,reps=5000):
    assert age in AGES
    sources=anchors(root)
    for t in ((64000,age) if age==65000 else (age,)):
        a,b=[label(m,t) for m in METHODS]
        for v in (a,b):
            sources[v]=source(root,v)
        x,y=[sources[v][1] for v in (a,b)]
        assert [v[0] for v in x['first']]==[v[0] for v in y['first']]
        assert x['initial']!=y['initial']
    report,panel,slots=matched(root,sources,age)
    proofs={str(k):reconcile(report,k,[old(m,k) for m in METHODS]) for k in (58,59)}
    if age==65000:
        proofs['64']=reconcile(report,64,[label(m,64000) for m in METHODS])
    stats={}
    counts={m:{k:int(v.sum()) for k,v in indicators(*data).items()} for m,data in panel.items()}
    for m,c in counts.items():
        assert c['clean']==report['totals'][m]['success']
    for a,b in schedule(age):
        item=compare(panel,slots,a,b,reps)
        for k,v in item['outcomes'].items():
            assert v['net']==counts[b][k]-counts[a][k]
        stats[b+'_minus_'+a]=item
    return dict(**report,counts=counts,pairs=stats,bootstrap=reps,anchors=proofs)


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    if len(sys.argv)==5:
        print(*job(root,sys.argv[2],sys.argv[3],int(sys.argv[4])))
    else:
        assert len(sys.argv)==3
        print(json.dumps(run(root,int(sys.argv[2])),indent=2,allow_nan=False))
