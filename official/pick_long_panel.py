"""Authenticate each data variant and pair its five raw banks against the shared parent."""
from pathlib import Path
import sys,json
import torch
import numpy as np
import clock_panel as early
import seven_panel as late
from pick_bracket import compare
import pick_long_source as native
from pick_long_source import source,device,key,digest
from five_banks import BANKS
from five_development import audit,five_log,summary
from fixed_five import STAMP,TASKS,verify
from global_suite import lanes
from grow_progress import same
from long_panel import indicators
from renew_report import pair
from replica_metric import check_slots

CODES=('W','R','P','A')
ARMS=('wpick','mixed','plain','stepwise')
AGES=(87,88,89,90)
PINS={87:'d6846273f6a2c24da5234383a51b8355874b9210cdd5d6d957c241cb04b6bcdb',
      88:'81181e8e2e3fde695e0141583aa1edd5f1eba3a164c729107007d973e050d014',
      89:'1ea65e787bc936c1b813314e9ec2f8773dbd1f810a50d7477f0b6881efab44ca',
      90:'13bb7dbc452a113ef480718e2b23fd3b7ab176df15c5a373ef1d8a41edf761ff'}


def origin(a):
    assert type(a) is int and a in AGES
    return 86 if a<=88 else 88


def at(a,m):
    k=origin(a)
    i=ARMS.index(m)
    if i<2:
        return key(k,m,a),native
    if a<=88:
        return early.label(m,a),early.api(m)
    return late.at(a,CODES[i])


def label(m,a):
    return at(a,m)[0]


def confirm(a,train):
    k=origin(a)
    assert list(train)==[label(m,a) for m in ARMS]
    assert len({v['sha'] for v in train.values()})==4
    for v in train.values():
        assert v['age']==a*1000 and v['entropy_off']==0
    w,r=list(train.values())[:2]
    assert w['dataset']=='wpick' and r['dataset']=='mixed'
    for v in (w,r):
        assert v['entropy_on']==1000*(a-k)
        assert v['receipt']==digest(native.HERE/f"pickLong118{v['dataset']}{k}.json")
    assert w['parent']!=r['parent'] and w['pilot']!=r['pilot']
    assert [line[0] for line in w['first']]==[line[0] for line in r['first']]
    pilots=[]
    for m,n in zip(ARMS[:2],(w,r)):
        path=native.HERE/f'{m.capitalize()}GrowplainS{k-4}U36.json'
        assert digest(path)==n['pilot']
        pilots.append(json.loads(path.read_bytes()))
    left,right=pilots
    assert left['rng_base']['ordinary']==right['rng_base']['ordinary']
    return compare(left['actions'],right['actions'],k-4)


def collect(root,a):
    homes=dict(at(a,m) for m in ARMS)
    names=list(homes)
    prior=Path(('clock' if a<89 else 'seven')+f'Point{a}.json')
    assert digest(prior)==digest(native.HERE/prior.name)==PINS[a]
    ref=json.loads(prior.read_bytes())
    src={n:homes[n].source(root,n) for n in names}
    train={n:d for n,(_,d) in src.items()}
    rng=confirm(a,train)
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
            assert logs[n]['gpu']==homes[n].device(n,seed)==device(names[0],seed)
            data[n].append(lanes(folder/(n+'.json'),row,raw[n]))
        records.append(dict(**rec,logs=logs))
        slots.append(slot)
    d=dict(machine='original',start=origin(a)*1000,at=a*1000,order=names,tasks=list(TASKS),trials=102400,slots=37530,
           manifest=STAMP,records=records,training=train,totals=summary(records,names),controls=PINS[a],rng=rng)
    verify(d)
    same(d,ref,names[2:])
    panel={m:indicators(*np.stack(data[n],axis=1)) for m,n in zip(CODES,names,strict=True)}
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
