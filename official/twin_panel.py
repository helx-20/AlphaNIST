"""Paired 89-92k five-bank checks. Bind both parent laws to the previous four-point result."""
from pathlib import Path
import sys,json
import torch
import numpy as np
import steady_source as baseline
import dense_source as native
from dense_source import digest
import twin_source as trial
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
M='w88mildbag88'
MR='w88backmild88'
PRIOR='c91f981c11844c5918382f29e50e5036dae299a1446001e987364c4bfce4cfb5'
AGES=(89,90,91,92)
CODES=('P','00','01','10','11')
ARMS=('plain',*trial.ARMS)
assert ARMS==('plain','stayfresh','lateback','stopback','stayback')


def api(m):
    return baseline if m=='plain' else trial


def label(m,a):
    assert m in ARMS and a in AGES
    return api(m).key(88,m,a)


def confirm(a,train):
    assert tuple(train)==(BASE,M,MR,*(label(m,a) for m in ARMS))
    assert len({z['sha'] for z in train.values()})==8
    assert len({train[label(m,a)]['pilot'] for m in ARMS})==5
    assert train[M]['parent']==train[MR]['parent']==train[BASE]['sha']
    assert train[M]['copies']==train[MR]['copies']==trial.BAGS['mildbag']
    assert train[M]['dataset']=='mildbag' and train[MR]['dataset']=='backmild'
    for m,(parent,restart) in trial.bags.ARMS.items():
        s=M if parent=='mildbag' else MR
        u=train[label(m,a)]
        assert u['recovery'] is restart and u['origin']==parent
        assert u['dataset']==m and u['code']==trial.REV
        assert u['parent']==train[s]['sha'] and u['copies']==train[s]['copies']
        assert u['initial_lr']==train[s]['lr'] and u['initial_risk']==train[s]['changes'][-1]['sha']
        assert (u['age'],u['entropy_on'],u['entropy_off'])==(a*1000,(a-88)*1000,0)
    for off,on in (('stayfresh','lateback'),('stopback','stayback')):
        x,y=train[label(off,a)],train[label(on,a)]
        for k in ('copies','age','parent','entropy_on','entropy_off','initial','first','receipt',
                  'initial_lr','initial_risk','initial_table','origin'):
            assert x[k]==y[k],(off,on,k)


def collect(root,a):
    names=[BASE,M,MR]+[label(m,a) for m in ARMS]
    assert trial.bags.gate(native.HERE)==PRIOR
    old=Path('returnPoint88.json')
    assert digest(old)==digest(native.HERE/old.name)
    refs=json.loads(old.read_bytes())
    homes={BASE:baseline,M:native,MR:recovery,**{label(m,a):api(m) for m in ARMS}}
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
            assert logs[n]['gpu']==homes[n].device(n,seed)==native.device(M,seed)
            data[n].append(lanes(folder/(n+'.json'),row,raw[n]))
        records.append(dict(**rec,logs=logs))
        slots.append(slot)
    control=Path(f'steady92plain{a}.json')
    assert digest(control)==digest(native.HERE/control.name)
    d=dict(machine='original',start=88000,at=a*1000,order=names,tasks=list(TASKS),trials=102400,slots=37530,
           manifest=STAMP,records=records,training=train,totals=summary(records,names),gate=PRIOR,
           inputs={p.name:digest(p) for p in (old,control)})
    verify(d)
    same(d,refs,names[:3])
    same(d,json.loads(control.read_bytes()),[names[3]])
    assert [d['totals'][n]['success'] for n in names[:3]]==[101378,101416,101472]
    panel={m:indicators(*np.stack(data[n],axis=1)) for m,n in zip(('start','M','MR',*CODES),names,strict=True)}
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
