"""Verify the registered single-leg control and both natural-reset forks, then pair raw lanes."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

from five_banks import BANKS
from five_development import audit,five_log,summary
from fixed_five import STAMP,TASKS,verify
from global_suite import lanes
from grow_progress import same
from long_panel import indicators
import renew_source as renew
from replica_metric import check_slots
from renew_stats import AGES,ARMS,PRICE,pair_keys,analyze
import steady_source as steady


def verifier(m):
    assert m in ARMS or m in PRICE
    return steady if m=='plain' else renew


def label(m,a):
    assert type(a) is int and a in AGES
    return verifier(m).key(72,m,a)


def check_sources(train,arms,ages):
    assert tuple(arms) in (ARMS,ARMS[:2],ARMS[::2],PRICE,PRICE[::2]) and tuple(ages) in (AGES,*[(a,) for a in AGES])
    assert list(train)==[label(m,a) for a in ages for m in arms]
    assert len(set(d['sha'] for d in train.values()))==len(train)
    ref=train[label('plain',ages[0])]
    assert len(ref['initial'])==len(ref['first'])==2
    for a in ages:
        for m in arms:
            r=train[label(m,a)]
            assert r['age']==a*1000 and r['entropy_on']==1000*(a-72) and r['entropy_off']==0
            assert [v['at'] for v in r['changes']]==[k for k in (64000,128000) if k<=32000*(a-72)]
            for k in ('initial','first','parent','receipt'):
                assert r[k]==ref[k]
            if m!='plain':
                assert r['rule']==m and r['limit']==20


def collect(root,arms,ages):
    src={label(m,a):verifier(m).source(root,label(m,a)) for a in ages for m in arms}
    train={n:i for n,(_,i) in src.items()}
    check_sources(train,arms,ages)
    names=list(src)
    models={n:(n,p) for n,(p,_) in src.items()}
    data={n:[] for n in names}
    slots=[]
    records=[]
    for i,(seed,stamp) in enumerate(BANKS.items()):
        folder=root/'fiveBanks'/str(seed)
        assert renew.digest(folder/'bank.pt')==stamp
        rec,raw,slot=audit(folder,seed,models)
        logs={}
        for n in names:
            row=rec['models'][n]
            assert row['sha']==train[n]['sha']
            logs[n]=five_log('original',n,seed,row,src[n][0],train[n]['log'],folder)
            oracle=steady if n.startswith('s') else renew
            assert logs[n]['gpu']==oracle.device(n,seed)==(0,0,1,0,1)[i]
            data[n].append(lanes(folder/(n+'.json'),row,raw[n]))
        records.append(dict(**rec,logs=logs))
        slots.append(slot)
    d=dict(machine='original',start=72000,ages=list(ages),arms=list(arms),order=names,
           tasks=list(TASKS),trials=102400,slots=37530,manifest=STAMP,records=records,
           training=train,totals=summary(records,names))
    verify(d)
    refs={}
    for a in ages:
        path=Path(f'steady76plain{a}.json')
        base=json.loads(path.read_bytes())
        same(d,base,[label('plain',a)])
        refs[path.name]=renew.digest(path)
    d['control_reports']=refs
    panel={n:indicators(*np.stack(v,axis=1)) for n,v in data.items()}
    slots=np.stack(slots)
    check_slots(slots)
    for n,z in panel.items():
        for k,col in [('clean','by_task'),('safety','safety'),('timeout','timeout')]:
            assert z[k].sum((0,2)).tolist()==d['totals'][n][col]
    return d,panel,slots


def pair(a,b):
    out={}
    for k in ('clean','safety','timeout','by100'):
        delta=a[k].astype(np.int8)-b[k].astype(np.int8)
        out[k]=dict(net=int(delta.sum()),increases=int((delta>0).sum()),decreases=int((delta<0).sum()),
                    by_task=delta.sum((0,2)).tolist(),by_bank=delta.sum((1,2)).tolist())
    for l in ('by_task','by_bank','net'):
        assert not np.asarray(sum(np.asarray(out[q][l]) for q in ('clean','safety','timeout'))).any()
    return out


def run(root,arms=ARMS,ages=AGES):
    assert (arms in (ARMS,PRICE) and ages==AGES) or (len(arms)==2 and len(ages)==1)
    d,panel,slots=collect(root,arms,ages)
    pairs=pair_keys(arms) if len(arms)==3 else ((arms[1],arms[0]),)
    d['pairs']={u+'_minus_'+v:{str(a):pair(panel[label(u,a)],panel[label(v,a)]) for a in ages}
                for u,v in pairs if u in arms and v in arms}
    if arms in (ARMS,PRICE):
        y=np.stack([panel[label(m,a)]['clean'] for m in arms for a in ages],-1)
        d['simultaneous']=analyze(y.reshape(*slots.shape,3,4),slots,arms=arms)
        inputs={}
        for m in arms[1:]:
            for a in ages:
                path=Path(f'renew{m}{a}.json')
                ref=json.loads(path.read_bytes())
                same(d,ref,[label(q,a) for q in ('plain',m)])
                k=m+'_minus_plain'
                assert ref['pairs'][k][str(a)]==d['pairs'][k][str(a)]
                inputs[path.name]=renew.digest(path)
        d['point_reports']=inputs
        for k,comp in d['pairs'].items():
            for a,v in comp.items():
                stat=d['simultaneous']['comparisons'][k]['stats'][a]
                assert abs(v['clean']['net']/1024.-stat['pp'])<1.e-10
                np.testing.assert_allclose(np.asarray(v['clean']['by_task'])/204.8,stat['by_task'],atol=1.e-10,rtol=0)
    return d


if __name__=='__main__':
    torch.set_num_threads(2)
    assert len(sys.argv) in (2,4)
    root=Path(sys.argv[1])
    if len(sys.argv)==2:
        out=run(root)
    elif sys.argv[2:]==['price','all']:
        out=run(root,PRICE)
    else:
        out=run(root,('plain',sys.argv[2]),(int(sys.argv[3]),))
    print(json.dumps(out,allow_nan=False,indent=2))
