"""Separate the extra time with entropy from changes in the gain during the last thousand updates."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from catalog_suite import source as screen
from five_banks import BANKS,OFFICIAL
from five_development import audit,five_log
from fixed_five import STAMP,TASKS,verify
from flat_suite import source as uniform
from global_suite import lanes
from grow_suite import source as extension
from long69_source import source as longer
from long_panel import indicators
from rank_sensitivity import draw
from replica_metric import check_slots
from state_risk import digest


ARMS=('plain','tree','flat')
END=(59,65,69)
STAGES={58:54,59:54,60:58,64:58,65:58,68:64,69:64}
METRICS=('clean','safety','timeout','by100')


def label(m,k):
    assert m in ARMS
    if k=='open65':
        return 'more'+m+'65'
    assert k in STAGES
    if k<60:
        return ('flow'+m if m!='flat' else 'flatplain')+str(k)
    if k<68:
        return ('grow'+m if m!='flat' else 'even')+str(k)
    return 'more'+m+str(k)


def bind(root,m,k):
    key=label(m,k)
    if k=='open65':
        f,loader=f'long69{key}.json',longer
    elif k<60:
        f,loader=f'catalog{k}.json',screen
    elif k<68 and m!='flat':
        f,loader=f'grow{k}.json',extension
    elif k<68:
        f,loader=f'even{k}.json',uniform
    else:
        f,loader=f'long69{key}.json',longer
    path,d=loader(root,key)
    report=json.loads(Path(f).read_bytes())
    verify(report)
    assert report['machine']=='original' and key in report['order']
    base=64 if k=='open65' else STAGES[k]
    off=0 if k=='open65' else int(k in END)*1000
    k=65 if k=='open65' else k
    assert d==report['training'][key] and d['age']==k*1000 and path.name==f'model_{k}000.pt'
    assert digest(path)==d['sha']==report['totals'][key]['sha']
    assert d['entropy_off']==off
    assert d['entropy_on']+d['entropy_off']==(k-base)*1000
    return path,d,f,report['records']


def schedule(last):
    assert last in END[1:]
    return [k for k in STAGES if k<=last]+(['open65'] if last>=69 else [])


def read(root,arms,last):
    assert arms and len(set(arms))==len(arms)
    index={}
    inputs={}
    records={}
    collect={}
    identity={}
    for m in arms:
        for k in schedule(last):
            name=label(m,k)
            path,d,f,rows=bind(root,m,k)
            base=64 if k=='open65' else STAGES[k]
            parent=OFFICIAL if base==54 else identity[label(m,base)]
            assert d['parent']==parent and d['sha'] not in identity.values()
            identity[name]=d['sha']
            inputs[f]=digest(Path(f))
            index[name]=(path,d)
            records[name]=rows
            collect[name]=[]
    slots=[]
    for j,(seed,stamp) in enumerate(BANKS.items()):
        folder=root/'fiveBanks'/str(seed)
        assert digest(folder/'bank.pt')==stamp
        row,raw,slot=audit(folder,seed,{m:(m,p) for m,(p,_) in index.items()})
        for name,(path,d) in index.items():
            prior=records[name][j]
            assert all(row[x]==prior[x] for x in ('seed','bank','slots','initial'))
            rec=row['models'][name]
            assert rec==prior['models'][name] and d['sha']==rec['sha']
            assert five_log('original',name,seed,rec,path,d['log'],folder)==prior['logs'][name]
            collect[name].append(lanes(folder/(name+'.json'),rec,raw[name]))
        slots.append(slot)
    slots=np.stack(slots)
    check_slots(slots)
    panel={m:indicators(*np.stack(rows,axis=1)) for m,rows in collect.items()}
    return panel,slots,inputs,identity


def contrasts(arms,last):
    rules={}
    def put(m,kind,k,terms):
        assert sum(terms.values())==0
        rules[f'{m}_{kind}_{k}']={label(m,a):v for a,v in terms.items()}
    ends=[k for k in END if k<=last]
    for m in arms:
        for k in ends:
            put(m,'cool',k,{k:1,k-1:-1})
        for b,a in zip(ends,ends[1:]):
            put(m,'end',a,{a:1,b:-1})
            put(m,'open',a,{a-1:1,b-1:-1})
            put(m,'cool_change',a,{a:1,a-1:-1,b:-1,b-1:1})
            put(m,'four',a,{a-1:1,a-5:-1})
            if a>=69:
                put(m,'four_change',a,{a-1:1,a-5:-2,a-9:1})
        if last>=69:
            put(m,'early',69,{'open65':1,64:-1})
            put(m,'late',69,{68:1,'open65':-1})
            put(m,'eight',69,{68:1,60:-1})
        if 'flat' in arms and m!='flat':
            for k in ends:
                rules[f'{m}_gap_{k}']={label(m,k):1,label('flat',k):-1}
            for b,a in zip(ends,ends[1:]):
                rules[f'{m}_gap_change_{a}']={label(m,a):1,label('flat',a):-1,label(m,b):-1,label('flat',b):1}
    assert set(v for spec in rules.values() for v in spec)=={label(m,k) for m in arms for k in schedule(last)}
    return rules


def totals(panel):
    by={}
    for m,data in panel.items():
        row={k:data[k].sum((0,2)).tolist() for k in METRICS}
        assert np.array_equal(sum(np.array(row[k]) for k in METRICS[:3]),np.full(5,20480))
        by[m]=row
    return by


def measure(panel,slots,arms,last,reps=5000):
    """One set of common slot draws for every checkpoint, including all interaction terms."""
    rules=contrasts(arms,last)
    by=totals(panel)
    order=list(panel)
    x=np.stack([panel[m]['clean'] for m in order],axis=-1).astype(np.int8)
    values=100*x.mean((0,1,2))
    draws=draw(x,slots,reps)
    result={}
    groups={}
    samples={}
    for title,coefs in rules.items():
        kind,age=title.split('_',1)[1].rsplit('_',1)
        age=int(age)
        d={k:sum(sign*np.array(by[m][k]) for m,sign in coefs.items()) for k in METRICS}
        assert not (d['clean']+d['safety']+d['timeout']).any()
        net={k:int(v.sum()) for k,v in d.items()}
        vec=np.array([coefs.get(m,0) for m in order])
        pp=float(values@vec)
        sample=draws@vec
        assert abs(pp-net['clean']/1024)<1.e-10
        distance={65:6,69:4}.get(age)
        span={'end':distance,'open':distance,'four':4,'cool':1,'early':1,'late':3,'eight':8}.get(kind)
        ci=np.percentile(sample,[2.5,97.5])
        row=dict(terms=coefs,net=net,clean_by_task=d['clean'].tolist(),pp=pp,interval=ci.tolist())
        if span:
            row['thousands']=span
            row['per_1000_pp']=pp/span
            row['per_1000_interval']=(ci/span).tolist()
        if kind in ('open','end','gap_change'):
            groups.setdefault(kind,[]).append(title)
        result[title]=row
        samples[title]=sample
    for m in arms:
        for a in END[1:]:
            if a>last:
                continue
            end,op,cool=(f'{m}_{key}_{a}' for key in ('end','open','cool_change'))
            for metric in METRICS:
                assert result[end]['net'][metric]==result[op]['net'][metric]+result[cool]['net'][metric]
            np.testing.assert_allclose(samples[end],samples[op]+samples[cool],rtol=0,atol=1.e-10)
        if last>=69:
            y=lambda key:samples[f'{m}_{key}']
            np.testing.assert_allclose(y('four_69'),y('early_69')+y('late_69'),atol=1e-10,rtol=0)
            np.testing.assert_allclose(y('eight_69'),y('four_65')+y('four_69'),atol=1e-10,rtol=0)
    simultaneous={}
    for name,labels in groups.items():
        errors=np.stack([samples[k]-result[k]['pp'] for k in labels],axis=1)
        radius=float(np.percentile(np.abs(errors).max(axis=1),95))
        simultaneous[name]=dict(labels=labels,radius=radius)
        for k in labels:
            pp=result[k]['pp']
            result[k]['simultaneous']=[pp-radius,pp+radius]
    return dict(by_task=by,comparisons=result,groups=simultaneous,bootstrap=reps)


def run(root,arms,last):
    panel,slots,inputs,models=read(root,arms,last)
    return dict(arms=list(arms),last=last,inputs=inputs,models=models,manifest=STAMP,
                tasks=list(TASKS),slots=37530,trials=102400,**measure(panel,slots,arms,last))


if __name__=='__main__':
    torch.set_num_threads(2)
    assert len(sys.argv)==4
    which=sys.argv[2]
    arms={'all':ARMS,'pair':ARMS[:2]}.get(which,(which,))
    print(json.dumps(run(Path(sys.argv[1]),arms,int(sys.argv[3])),indent=2,allow_nan=False))
