"""Five held-out banks, one common baseline and three pre-specified continuations."""
from pathlib import Path
import sys,json
import torch
import numpy as np
import steady_source as baseline
import return_panel as short
import twin_panel as mid
import hundred_source as late
from hundred_source import digest,HERE
from five_banks import BANKS
from five_development import audit,five_log,summary
from fixed_five import STAMP,TASKS,verify
from global_suite import lanes
from grow_progress import same
from long_panel import indicators
from renew_report import pair
from replica_metric import check_slots

BASE=short.BASE
CODES=('P','M','MR')
ARMS=tuple(late.ARMS)
OLD=('plain','mildbag','backmild')
AGES=(*short.AGES,*mid.AGES,*late.AGES)
assert ARMS==('plain','stayfresh','stayback') and BASE==mid.BASE=='s84plain84'


def at(a,m):
    assert type(a) is int and a in AGES and m in CODES
    t=CODES.index(m)
    if a<=88:
        name=OLD[t]
        return short.label(name,a),short.api(name)
    name=ARMS[t]
    if a<=92:
        return mid.label(name,a),mid.api(name)
    return late.key(92 if a==96 else 96,name,a),late


def origin(a):
    assert a in AGES
    return ((a-1)//4)*4


def report(file):
    p=Path(file)
    assert digest(p)==digest(HERE/file)
    v=json.loads(p.read_bytes())
    verify(v)
    return v


def match(a,train,previous):
    k=origin(a)
    labels=[at(a,m)[0] for m in CODES]
    assert tuple(train)==(BASE,*labels) and len({v['sha'] for v in train.values()})==4
    assert len({train[n]['pilot'] for n in labels})==3
    assert train[BASE]['age']==84000 and train[BASE]['sha']==previous[BASE]['sha']
    for name,m,tag in zip(labels,CODES,ARMS,strict=True):
        x=train[name]
        old=previous[BASE if k==84 else at(k,m)[0]]
        assert x['age']==a*1000 and x['parent']==old['sha'] and old['age']==k*1000
        assert (x['entropy_on'],x['entropy_off'])==((a-k)*1000,0)
        assert x.get('recovery',False)==(m=='MR')
        if a>=96:
            assert x['dataset']==tag and x['copies']==late.law(tag)['copies']
        if a>=96 or a>=89 and m!='P':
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
    first=get('returnPoint88.json')
    prior=first if k<=88 else get(f'hundredPoint{k}.json')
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
    if a<=88:
        same(d,get(f'returnPoint{a}.json'),names)
    elif a<=92:
        same(d,get(f'steady92plain{a}.json'),[names[1]])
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
