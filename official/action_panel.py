"""Check four action-intervention arms and two published controls on exactly the same trials."""
import json,sys
from pathlib import Path
import numpy as np
import torch

from five_banks import BANKS
from five_development import audit,five_log,summary
from fixed_five import TASKS,STAMP,verify
from global_suite import lanes
from grow_progress import same
from long_panel import indicators
from renew_report import pair
from replica_metric import check_slots
from state_risk import digest
import sprint_panel as old
import action_source as src
from action_signal import ARMS as ACTIVE
from probe_panel import read

GATE='1c847d940007ec7b6ff06e7c61cbf540a9545421173c2f3d6062a511bc1d12b5'
LOCK='cd66ae4a3495887504486c3efe2a635157505102ffab8550d2c621285e21b26f'
PRIOR='sprintFull80.json'
HERE=src.HERE
AGES=old.AGES
NEW=tuple(ACTIVE)
assert NEW==('warnbase','warntail','warnloss','warnpair')
REF=('sprint','plain')
ARMS=(*REF,*NEW)


def origin(m,a):
    assert a in AGES and m in ARMS
    return src if m in NEW else old.origin(m,a)


def label(m,a):
    return origin(m,a).key(72 if a<=76 else 76,m,a)


def reference(a):
    assert a in AGES
    return Path(f'actionPoint{a}.json')


def originals():
    old_panel=read(PRIOR)
    verify(old_panel)
    assert old_panel['gate']==digest(src.REPO/src.GATE)==GATE
    assert old_panel['ages']==list(AGES)
    assert digest(HERE/'ACTION_TRAIN_CN.md')==LOCK
    return old_panel


def evidence(a):
    p=reference(a)
    assert digest(p)==digest(HERE/p.name)
    row=json.loads(p.read_bytes())
    verify(row)
    assert row['ages']==[a] and row['order']==[label(m,a) for m in ARMS]
    assert row['gate']==GATE and row['seal']==LOCK
    return row


def validate(a,train,previous):
    assert a in AGES and list(train)==[label(m,a) for m in ARMS]
    assert len({v['sha'] for v in train.values()})==len(ARMS)
    s,b,*fresh=[train[label(m,a)] for m in ARMS]
    for v in fresh:
        assert s['gate']==v['gate']==GATE
        assert s['fit']==v['fit']=='963cd61807e8b127db8cb97ae65e4ce056afeaadab942fdc6bb02a918a11b0fd'
        assert v['limit']==s['limit']==40 and v['rule']==s['rule']=='price' and v['center']==s['center']
    updates=((a-73)%4+1)*1000
    for x in train.values():
        assert x['age']==a*1000 and x['entropy_on']==updates and x['entropy_off']==0
        assert [t['at'] for t in x['changes']]==[t for t in (64000,128000) if t<=updates*32]
        assert len(x['first'])==len(x['initial'])==2
        assert [z[0] for z in x['first']]==[z[0] for z in s['first']]
    if a<=76:
        assert previous is None
        assert all(s[k]==v[k]==b[k] for v in fresh for k in ('parent','receipt','first','initial'))
    else:
        assert previous and len({r['receipt'] for r in train.values()})==len(ARMS)
        for m in ARMS:
            assert train[label(m,a)]['parent']==previous['totals'][label(m,76)]['sha']


def collect(root,a):
    d=originals()
    names=[label(m,a) for m in ARMS]
    files={PRIOR:digest(Path(PRIOR)),'ACTION_TRAIN_CN.md':LOCK,'sprintGate76.json':GATE}
    previous=None
    if a>76:
        previous=evidence(76)
        same(previous,d,[label(m,76) for m in REF])
        files[reference(76).name]=digest(reference(76))
    paths={n:origin(m,a).source(root,n) for m,n in zip(ARMS,names,strict=True)}
    train={n:v[1] for n,v in paths.items()}
    validate(a,train,previous)
    actors={n:(n,t[0]) for n,t in paths.items()}
    parts={n:[] for n in names}
    records=[]
    slots=[]
    for i,(s,h) in enumerate(BANKS.items()):
        folder=root/'fiveBanks'/str(s)
        assert digest(folder/'bank.pt')==h
        rec,raw,ids=audit(folder,s,actors)
        logs={}
        for m,n in zip(ARMS,names,strict=True):
            row=rec['models'][n]
            assert row['sha']==train[n]['sha']
            logs[n]=five_log('original',n,s,row,paths[n][0],train[n]['log'],folder)
            assert logs[n]['gpu']==origin(m,a).device(n,s)==[0,0,1,0,1][i]
            parts[n].append(lanes(folder/(n+'.json'),row,raw[n]))
        slots.append(ids)
        records.append(dict(**rec,logs=logs))
    ans=dict(machine='original',start=72000,ages=[a],order=names,gate=GATE,seal=LOCK,
             tasks=list(TASKS),trials=102400,slots=37530,manifest=STAMP,records=records,
             training=train,totals=summary(records,names),files=files)
    same(ans,d,names[:2])
    slots=np.stack(slots)
    check_slots(slots)
    panel={}
    for m,n in zip(ARMS,names,strict=True):
        z=indicators(*np.stack(parts[n],axis=1))
        for k,col in [('clean','by_task'),('safety','safety'),('timeout','timeout')]:
            assert z[k].sum((0,2)).tolist()==ans['totals'][n][col]
        panel[m]=z
    assert pair(panel['sprint'],panel['plain'])==d['pairs']['sprint_plain'][str(a)]
    ans['pairs']={f'{x}_{y}':pair(panel[x],panel[y]) for j,x in enumerate(ARMS)
                  for y in ARMS[:j]}
    assert len(ans['pairs'])==15
    return ans,panel,slots


if __name__=='__main__':
    assert len(sys.argv)==3
    torch.set_num_threads(2)
    print(json.dumps(collect(Path(sys.argv[1]),int(sys.argv[2]))[0],indent=2,allow_nan=False))
