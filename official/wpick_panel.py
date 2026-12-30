"""Authenticate each data variant and pair its five raw banks against the shared parent."""
from pathlib import Path
import sys,json
import torch
import numpy as np
import steady_source as parent
import wpick_source as native
from wpick_source import source,device,key,digest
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
CODES=('P','W','R')
ARMS=('plain','wpick','mixed')
AGES=tuple(range(85,87))
assert tuple(native.ARMS)==ARMS


def label(m,a):
    assert m in ARMS and a in AGES
    return key(84,m,a)


def confirm(a,train):
    assert tuple(train)==(BASE,*(label(m,a) for m in ARMS))
    base=train[BASE]
    assert len({z['sha'] for z in train.values()})==4
    assert base['age']==84000 and base['entropy_off']==0 and base['entropy_on']==4000
    assert base['sha']=='717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa'
    first=None
    for m in ARMS:
        u=train[label(m,a)]
        assert u['age']==a*1000 and u['parent']==base['sha'] and u['dataset']==m
        assert u['copies'] is None
        assert u['entropy_on']==(a-84)*1000 and u['entropy_off']==0
        assert u['code']==(native.TRAIN if m=='plain' else native.RREV if m=='mixed' else native.REV)
        stream=[r[0] for r in u['first']]
        assert len(stream)==len(set(stream))==2 and first in (None,stream)
        first=stream
    assert len({train[label(m,a)]['pilot'] for m in ARMS})==3
    for col in ('first','initial','parent','receipt'):
        assert all(train[label(m,a)][col]==train[label('plain',a)][col] for m in ARMS)


def collect(root,a):
    names=[BASE]+[label(m,a) for m in ARMS]
    prior=Path('steady84plain84.json')
    assert digest(prior)==digest(native.HERE/prior.name)==PIN
    refs=json.loads(prior.read_bytes())
    src={n:(parent.source if n==BASE else source)(root,n) for n in names}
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
            assert logs[n]['gpu']==(parent.device if n==BASE else device)(n,seed)==device(names[1],seed)
            data[n].append(lanes(folder/(n+'.json'),row,raw[n]))
        records.append(dict(**rec,logs=logs))
        slots.append(slot)
    d=dict(machine='original',start=84000,at=a*1000,order=names,tasks=list(TASKS),trials=102400,slots=37530,
           manifest=STAMP,records=records,training=train,totals=summary(records,names),baseline=PIN)
    verify(d)
    same(d,refs,[BASE])
    assert d['totals'][BASE]['success']==101378
    control=Path(f'densePoint{a}.json')
    assert digest(control)==digest(native.HERE/control.name)
    p=json.loads(control.read_bytes())
    w=label('plain',a)
    same(d,p,[BASE,w])
    assert train[w]==p['training'][w] and d['totals'][w]==p['totals'][w]
    pair_file=Path(f'packetPoint{a}.json')
    assert digest(pair_file)==digest(native.HERE/pair_file.name)=={
        85:'ac3d1061a2fb119e8b48b74e9a72416f91cd40828f1cc598630e4c5f90a22a6e',
        86:'0be89177e1a122952a408f4a02f105b7a39dc1985abe6fe3e5ec02d5fe717509'}[a]
    kept=json.loads(pair_file.read_bytes())
    r=label('mixed',a)
    same(d,kept,[BASE,w,r])
    for name in (BASE,w,r):
        assert train[name]==kept['training'][name] and d['totals'][name]==kept['totals'][name]
    d['controls']=digest(pair_file)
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
