"""Check two extended data arms against the native reference on paired trials."""
from pathlib import Path
import sys,json
import torch
import numpy as np
import steady_source as baseline
import hundred_panel as controls
from hundred_source import digest,HERE
import lead_source as early
import sustain_source as late
from five_banks import BANKS
from five_development import audit,five_log,summary
from fixed_five import STAMP,TASKS,verify
from global_suite import lanes
from grow_progress import same
from long_panel import indicators
from renew_report import pair
from replica_metric import check_slots

BASE=controls.BASE
CODES=(*controls.CODES,'T8','T24')
AGES=tuple(range(85,93))
origin=controls.origin
report=controls.report


def at(a,m):
    assert type(a) is int and a in AGES and m in CODES
    if m in controls.CODES:
        return controls.at(a,m)
    mod=early if a<=88 else late
    tag=tuple(mod.ARMS)[int(m=='T24')]
    assert tag==(('latewide' if m=='T24' else 'lateeight') if a<=88 else
                 ('sustwide' if m=='T24' else 'susteight'))
    return mod.key(origin(a),tag,a),mod


def match(a,train,previous):
    k=origin(a)
    labels=[at(a,m)[0] for m in CODES]
    assert tuple(train)==(BASE,*labels) and len({v['sha'] for v in train.values()})==6
    assert len({train[n]['pilot'] for n in labels})==5
    assert train[BASE]['age']==84000 and train[BASE]['sha']==previous[BASE]['sha']
    controls.match(a,{n:train[n] for n in (BASE,*labels[:3])},previous)
    for m,n in zip(CODES[3:],labels[3:],strict=True):
        x=train[n]
        old=previous[BASE if k==84 else at(k,m)[0]]
        assert x['age']==a*1000 and x['parent']==old['sha'] and old['age']==k*1000
        assert (x['entropy_on'],x['entropy_off'])==((a-k)*1000,0)
        assert x['recovery'] is True and x['copies']==early.DIGEST==late.DATA
        assert x['copies']==train[labels[1]]['copies']
        assert x['assignment']==n[3:-2] and x['dataset']=='mildbag'
        if k==88:
            assert x['initial_lr']==old['lr'] and x['initial_risk']==old['changes'][-1]['sha']
            assert x['origin']==old['assignment'] and old['changes'][-1]['at']==128000
    if k==84:
        for key in ('age','first','parent','initial','receipt','copies'):
            assert train[labels[2]][key]==train[labels[3]][key]==train[labels[4]][key]


def collect(root,a):
    k=origin(a)
    names=[BASE]+[at(a,m)[0] for m in CODES]
    homes={BASE:baseline,**dict(at(a,m) for m in CODES)}
    refs={}
    def get(f):
        result=report(f)
        refs[f]=digest(Path(f))
        return result
    first=get(f'hundredPoint{a}.json')
    prior=first if k==84 else get('leadPoint88.json')
    src={n:homes[n].source(root,n) for n in names}
    train={n:d for n,(_,d) in src.items()}
    match(a,train,prior['training'])
    records=[]
    slots=[]
    data={n:[] for n in names}
    models={n:(n,path) for n,(path,_) in src.items()}
    for seed,stamp in BANKS.items():
        folder=root/'fiveBanks'/str(seed)
        assert digest(folder/'bank.pt')==stamp
        rec,raw,slot=audit(folder,seed,models)
        logs={}
        for n in names:
            row=rec['models'][n]
            assert row['sha']==train[n]['sha']
            logs[n]=five_log('original',n,seed,row,src[n][0],train[n]['log'],folder)
            assert logs[n]['gpu']==homes[n].device(n,seed)==baseline.device(BASE,seed)
            data[n].append(lanes(folder/(n+'.json'),row,raw[n]))
        records.append(dict(**rec,logs=logs))
        slots.append(slot)
    d=dict(machine='original',start=k*1000,at=a*1000,order=names,tasks=list(TASKS),trials=102400,slots=37530,
           manifest=STAMP,records=records,training=train,totals=summary(records,names),inputs=refs)
    verify(d)
    same(d,first,names[:4])
    assert d['totals'][BASE]['success']==101378
    panel={m:indicators(*np.stack(data[n],axis=1)) for m,n in zip(('start',*CODES),names,strict=True)}
    slots=np.stack(slots)
    check_slots(slots)
    for m,n in zip(panel,names,strict=True):
        for code,f in [('clean','by_task'),('safety','safety'),('timeout','timeout')]:
            assert panel[m][code].sum((0,2)).tolist()==d['totals'][n][f]
    d['comparisons']={x+'_'+y:pair(panel[x],panel[y])
                       for i,x in enumerate(panel) for y in list(panel)[:i]}
    d['target']={m:102400-d['totals'][n]['success']<=102 for m,n in zip(CODES,names[1:],strict=True)}
    return d,panel,slots


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(collect(Path(sys.argv[1]),int(sys.argv[2]))[0],indent=2,allow_nan=False))
