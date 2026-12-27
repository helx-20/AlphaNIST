"""Check four action-advice arms and three published controls on exactly the same trials."""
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
import action_panel as old
import focus_source as src
import redo_source as repeat
import retry_source as retry
from slot_probe import read

GATE='1c847d940007ec7b6ff06e7c61cbf540a9545421173c2f3d6062a511bc1d12b5'
LOCK='c5f1b87745e648e34c39a341a061afb67b0d85e5753f6c2b2c926f21893b727f'
PRIOR='actionFull80.json'
PREV='889f87fa3df1654174094bfeedcf8b50bdac1229740ebfb62e4c37d040c06f53'
HERE=src.HERE
AGES=old.AGES
NEW=('baseredo','focuspair','meanredo','riskmean')
assert tuple(repeat.ARMS)==NEW[::2]
REF=('warnbase','plain','warnloss')
ARMS=(*REF,*NEW)


RERUN='FOCUS_REDO_CN.md'
REDO='2741d112468f83bacef510d4b52ef8a127ab767203028944a33a1787c09b78bc'
STREAM='SearchGrowplainS74U4000.json'
SEED_FILE='b750cbb49f412496fcd491dd120af97731c402bbf1174684f07f3f743676adb7'


def check_stream(actions):
    # A later physical action can differ after the first split. The draws must match.
    assert digest(HERE/STREAM)==SEED_FILE
    control=json.loads((HERE/STREAM).read_bytes())
    assert control['stem']==STREAM[:-5] and control['updates']==4000
    assert len(actions)==len(control['actions'])==2
    for i,(x,y) in enumerate(zip(actions,control['actions'],strict=True)):
        assert len(x['before'])==len(x['after'])==len(x['actions'])==32
        assert x['seed']==y['seed']==74+i and x['actions'][0]==y['actions'][0]
        assert all(x[k]==y[k] for k in ('before','after','update'))


def origin(m,a):
    assert a in AGES and m in ARMS
    if m=='riskmean' and a>76:
        return retry
    if m in repeat.ARMS:
        return repeat
    return src if m in NEW else old.origin(m,a)


def label(m,a):
    return origin(m,a).key(72 if a<=76 else 76,m,a)


def reference(a):
    assert a in AGES
    return Path(f'redoPoint{a}.json')


def originals():
    old_panel=read(PRIOR,{PRIOR:PREV})
    assert old_panel['gate']==digest(src.REPO/src.GATE)==GATE
    assert old_panel['seal']==old.LOCK and set(old_panel['pairs'])==set(map(str,AGES))
    assert digest(HERE/'FOCUS_TRAIN_CN.md')==LOCK
    assert digest(HERE/RERUN)==REDO
    return old_panel


def evidence(a):
    p=reference(a)
    assert digest(p)==digest(HERE/p.name)
    row=json.loads(p.read_bytes())
    verify(row)
    assert row['ages']==[a] and row['order']==[label(m,a) for m in ARMS]
    assert row['gate']==GATE and row['seal']==LOCK
    assert row['files'][RERUN]==REDO==digest(HERE/RERUN)
    if a<=76:
        assert row['files'][STREAM]==SEED_FILE==digest(HERE/STREAM)
        assert 'FOCUS_RETRY_CN.md' not in row['files']
    else:
        assert row['files']['FOCUS_RETRY_CN.md']==retry.PLAN==digest(HERE/'FOCUS_RETRY_CN.md')
        link_retry(a,row['training'],evidence(76))
    return row


def link_retry(a,train,previous):
    n=label('riskmean',a)
    assert n==f'f80riskretry{a}' and f'f80riskmean{a}' not in train
    assert train[n]['receipt']==retry.PARENT==digest(HERE/'riskmeanParent76.json')
    parent=json.loads((HERE/'riskmeanParent76.json').read_bytes())
    assert parent['actor']==previous['totals']['f76riskmean76']['sha']==train[n]['parent']
    assert parent['method']=='riskmean' and parent['job']=='RenewRiskmeanS74U4000'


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
        for m in NEW:
            check_stream(train[label(m,a)]['actions'])
        assert all(s[k]==v[k]==b[k] for v in fresh for k in ('parent','receipt','first','initial'))
    else:
        assert previous and len({r['receipt'] for r in train.values()})==len(ARMS)
        link_retry(a,train,previous)
        for m in ARMS:
            assert train[label(m,a)]['parent']==previous['totals'][label(m,76)]['sha']


def collect(root,a):
    d=originals()
    names=[label(m,a) for m in ARMS]
    files={PRIOR:digest(Path(PRIOR)),'FOCUS_TRAIN_CN.md':LOCK,'sprintGate76.json':GATE}
    files[RERUN]=REDO
    if a<=76:
        files[STREAM]=SEED_FILE
    previous=None
    if a>76:
        assert retry.PLAN==digest(HERE/'FOCUS_RETRY_CN.md')
        files['FOCUS_RETRY_CN.md']=retry.PLAN
        previous=evidence(76)
        same(previous,old.evidence(76),[label(m,76) for m in REF])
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
    previous_point=old.evidence(a)
    key=old.reference(a)
    assert digest(key)==d['files'][key.name]
    files[key.name]=digest(key)
    same(ans,previous_point,names[:3])
    for n in names[:3]:
        assert train[n]==d['training'][n] and ans['totals'][n]==d['totals'][n]
    slots=np.stack(slots)
    check_slots(slots)
    panel={}
    for m,n in zip(ARMS,names,strict=True):
        z=indicators(*np.stack(parts[n],axis=1))
        for k,col in [('clean','by_task'),('safety','safety'),('timeout','timeout')]:
            assert z[k].sum((0,2)).tolist()==ans['totals'][n][col]
        panel[m]=z
    for k in ('warnbase_plain','warnloss_plain','warnloss_warnbase'):
        l,r=k.split('_')
        assert pair(panel[l],panel[r])==d['pairs'][str(a)][k]
    ans['pairs']={f'{x}_{y}':pair(panel[x],panel[y]) for j,x in enumerate(ARMS)
                  for y in ARMS[:j]}
    assert len(ans['pairs'])==21
    return ans,panel,slots


if __name__=='__main__':
    assert len(sys.argv)==3
    torch.set_num_threads(2)
    print(json.dumps(collect(Path(sys.argv[1]),int(sys.argv[2]))[0],indent=2,allow_nan=False))
