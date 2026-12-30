"""Validate post-100k trial records and each arm's own continuation."""
from pathlib import Path
import sys,json
import torch
import numpy as np
import steady_source as baseline
import seven_panel as previous
import hundred_panel as control
import road_source as late
from road_source import digest,HERE,AGES
from five_banks import BANKS
from five_development import audit,five_log,summary
from fixed_five import STAMP,TASKS,verify
from global_suite import lanes
from grow_progress import same
from long_panel import indicators
from renew_report import pair
from replica_metric import check_slots

BASE=control.BASE
CODES=('P','DR','A')
ARMS=tuple(late.ARMS)
assert ARMS==('plain','backdeep','stepwise') and BASE==previous.BASE


def origin(a):
    assert type(a) is int and a in AGES
    return ((a-1)//4)*4


def at(a,m):
    assert m in CODES
    return late.key(origin(a),ARMS[CODES.index(m)],a),late


report=previous.report


def match(a,train,prior):
    k=origin(a)
    labels=[at(a,m)[0] for m in CODES]
    assert tuple(train)==(BASE,*labels) and len({v['sha'] for v in train.values()})==4
    assert len({train[n]['pilot'] for n in labels})==3
    assert train[BASE]['age']==84000 and train[BASE]['sha']==prior[BASE]['sha']
    for name,m,tag in zip(labels,CODES,ARMS,strict=True):
        x=train[name]
        old=prior[(previous.at if k==100 else at)(k,m)[0]]
        assert x['age']==a*1000 and x['parent']==old['sha'] and old['age']==k*1000
        assert (x['entropy_on'],x['entropy_off'])==((a-k)*1000,0)
        assert x['dataset']==old['dataset']==tag
        assert x['recovery']==old['recovery']==(m!='P')
        if m!='P':
            assert x['clock']==old['clock']==tag
        assert x['copies']==old['copies']==late.law(tag)['copies']
        assert x['initial_lr']==old['lr'] and x['initial_risk']==old['changes'][-1]['sha']
        assert old['changes'][-1]['at']==128000


def collect(root,a):
    k=origin(a)
    names=[BASE]+[at(a,m)[0] for m in CODES]
    homes={BASE:baseline,**dict(at(a,m) for m in CODES)}
    refs={}
    def get(f):
        result=report(f)
        refs[f]=digest(Path(f))
        return result
    first=get('sevenPoint100.json')
    prior=first if k==100 else get(f'roadPoint{k}.json')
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
    same(d,first,[BASE])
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
