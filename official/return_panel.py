"""Authenticate and pair recovery starts with the corresponding original data arms."""
from pathlib import Path
import sys,json
import torch
import numpy as np
import steady_source as parent
import dense_source as native
from dense_source import digest
import dense_panel as base_panel
import return_source as recovery
from five_banks import BANKS
from five_development import audit,five_log,summary
from fixed_five import STAMP,TASKS,verify
from global_suite import lanes
from grow_progress import same
from long_panel import indicators
from renew_report import pair
from replica_metric import check_slots

BASE='s84plain84'
PIN='d50a4a3689300bddbda2634cb7ded18ff00d976d263d77ec135edf0736efa8a5'
CODES=base_panel.CODES+('PR','MR','DR')
ARMS=base_panel.ARMS+tuple(recovery.ARMS)
AGES=tuple(range(85,89))
assert tuple(recovery.bags.ARMS.values())==base_panel.ARMS


def api(m):
    return native if m in native.ARMS else recovery


def label(m,a):
    assert m in ARMS and a in AGES
    return api(m).key(84,m,a)


def confirm(a,train):
    assert tuple(train)==(BASE,*(label(m,a) for m in ARMS))
    base=train[BASE]
    assert len({z['sha'] for z in train.values()})==7
    keys=[BASE]+[label(m,a) for m in native.ARMS]
    base_panel.confirm(a,{k:train[k] for k in keys})
    for m,f in recovery.bags.ARMS.items():
        u=train[label(m,a)]
        v=train[label(f,a)]
        assert u['recovery'] is True and u['dataset']==m and u['code']==recovery.REV
        for k in ('copies','age','parent','entropy_on','entropy_off','initial','first','receipt'):
            assert u[k]==v[k],(m,k)
    assert len({train[label(m,a)]['pilot'] for m in ARMS})==6


def collect(root,a):
    names=[BASE]+[label(m,a) for m in ARMS]
    prior=Path('steady84plain84.json')
    assert digest(prior)==digest(native.HERE/prior.name)==PIN
    refs=json.loads(prior.read_bytes())
    homes={BASE:parent,**{label(m,a):api(m) for m in ARMS}}
    src={n:homes[n].source(root,n) for n in names}
    train={n:d for n,(_,d) in src.items()}
    confirm(a,train)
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
            assert logs[n]['gpu']==homes[n].device(n,seed)==native.device(names[1],seed)
            data[n].append(lanes(folder/(n+'.json'),row,raw[n]))
        records.append(dict(**rec,logs=logs))
        slots.append(slot)
    d=dict(machine='original',start=84000,at=a*1000,order=names,tasks=list(TASKS),trials=102400,slots=37530,
           manifest=STAMP,records=records,training=train,totals=summary(records,names),baseline=PIN)
    verify(d)
    same(d,refs,[BASE])
    old=Path(f'densePoint{a}.json')
    assert digest(old)==digest(native.HERE/old.name)
    prev=json.loads(old.read_bytes())
    assert prev['order']==names[:4]
    verify(prev)
    same(d,prev,names[:4])
    d['controls']=digest(old)
    assert d['totals'][BASE]['success']==101378
    panel={m:indicators(*np.stack(data[n],axis=1)) for m,n in zip(('start',*CODES),names,strict=True)}
    slots=np.stack(slots)
    check_slots(slots)
    for m,n in zip(panel,names,strict=True):
        for code,f in [('clean','by_task'),('safety','safety'),('timeout','timeout')]:
            assert panel[m][code].sum((0,2)).tolist()==d['totals'][n][f]
    d['comparisons']={x+'_'+y:pair(panel[x],panel[y])
                       for i,x in enumerate(panel) for y in list(panel)[:i]}
    d['target']={m:102400-d['totals'][label(t,a)]['success']<=102 for m,t in zip(CODES,ARMS,strict=True)}
    return d,panel,slots


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(collect(Path(sys.argv[1]),int(sys.argv[2]))[0],indent=2,allow_nan=False))
