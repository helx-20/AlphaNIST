"""Check all five banks for the new arms and the earlier matched experiments."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from five_banks import BANKS
from five_development import audit,five_log,summary
from fixed_five import STAMP,TASKS,verify
from global_suite import lanes
from grow_progress import same
from long_panel import indicators
from renew_report import pair
from replica_metric import check_slots
import renew_source as start
import price_source as tail
import steady_source as steady
import sprint_source as sprint
from sprint_stats import FULL,analyze
from sprint_gate import decision,OLD
from renew_build import encode
from state_risk import digest

AGES=tuple(range(73,81))
ARMS=('plain','price','sprint')
PRIOR='86399f443ba86940f1aa86daefd74a53f0115f123e65ebdd378e94c9fe38ab02'


def origin(m,a):
    assert a in AGES and m in (*ARMS,'duration','head')
    assert m in ARMS or a<=76
    return steady if m=='plain' else sprint if m=='sprint' else start if a<=76 else tail


def label(m,a):
    return origin(m,a).key(72 if a<=76 else 76,m,a)


def points(ages):
    assert ages==AGES or (len(ages)==1 and ages[0] in AGES)
    return [(m,a) for a in ages for m in (*ARMS,'head','duration')
            if m in ARMS or (ages==AGES and a<=76)]


def reference(m,a):
    if m=='plain':
        return Path(f'steady{76 if a<=76 else 80}plain{a}.json')
    return Path(f'sprintPoint{a}.json' if m=='sprint' else f'renew{m}{a}.json')


def validate(train,ages,cfg,gate,parents):
    assert list(train)==[label(*k) for k in points(ages)]
    assert len({v['sha'] for v in train.values()})==len(train)
    assert cfg['train'] and cfg['limit']==5*cfg['frozen']//4
    assert cfg['age'] in (8,32) and cfg['limit'] in (5,10,20,40)
    short={}
    for m,a in points(ages):
        base=train[label('plain',a)]
        v=train[label(m,a)]
        leg=72 if a<=76 else 76
        count=(a-leg)*1000
        assert v['age']==a*1000 and v['entropy_on']==count and v['entropy_off']==0
        assert [z['at'] for z in v['changes']]==[x for x in (64000,128000) if x<=32*count]
        assert len(v['initial'])==len(v['first'])==2
        for key in ('parent','initial','first','pilot','receipt'):
            assert v[key]==short.setdefault((leg,m,key),v[key])
        if leg==72:
            assert all(v[k]==base[k] for k in ('parent','first','initial','receipt'))
        else:
            assert v['parent']==parents[m]
            assert [r[0] for r in v['first']]==[r[0] for r in base['first']]
        if m=='sprint':
            assert v['gate']==gate and v['fit']==cfg['scorer']
            assert v['limit']==cfg['limit'] and v['rule']=='price'
            assert v['center']==train[label('price',a)]['center']
        elif m!='plain':
            assert v['rule']==m and v['limit']==20 and v['fit']==OLD
    if ages==AGES:
        assert parents=={m:train[label(m,76)]['sha'] for m in ARMS}
    if ages[-1]>76:
        assert set(parents)==set(ARMS) and len(set(parents.values()))==3


def collect(root,ages):
    cfg=decision(sprint.HERE)
    f=sprint.REPO/sprint.GATE
    assert f.read_bytes()==encode(cfg)
    gate=digest(f)
    keys=points(ages)
    lookup={label(m,a):(m,a) for m,a in keys}
    paths={k:origin(m,a).source(root,k) for k,(m,a) in lookup.items()}
    train={k:x for k,(_,x) in paths.items()}
    refs={f.name:gate}
    parents={}
    if ages[-1]>76:
        p=reference('sprint',76)
        base=json.loads(p.read_bytes())
        verify(base)
        assert base['gate']==gate
        assert base['ages']==[76] and base['order']==[label(m,76) for m in ARMS]
        refs[p.name]=digest(p)
        parents={m:base['totals'][label(m,76)]['sha'] for m in ARMS}
    validate(train,ages,cfg,gate,parents)
    names=list(train)
    actors={k:(k,v[0]) for k,v in paths.items()}
    data={n:[] for n in names}
    records=[]
    slots=[]
    for i,(seed,h) in enumerate(BANKS.items()):
        folder=root/'fiveBanks'/str(seed)
        assert digest(folder/'bank.pt')==h
        rec,raw,slot=audit(folder,seed,actors)
        logs={}
        for n,(m,a) in lookup.items():
            row=rec['models'][n]
            assert row['sha']==train[n]['sha']
            logs[n]=five_log('original',n,seed,row,paths[n][0],train[n]['log'],folder)
            assert logs[n]['gpu']==origin(m,a).device(n,seed)==[0,0,1,0,1][i]
            data[n].append(lanes(folder/(n+'.json'),row,raw[n]))
        records.append(dict(**rec,logs=logs))
        slots.append(slot)
    d=dict(machine='original',start=72000,ages=list(ages),order=names,gate=gate,settings=cfg,
           tasks=list(TASKS),trials=102400,slots=37530,manifest=STAMP,records=records,
           training=train,totals=summary(records,names),parents=parents,files=refs)
    verify(d)
    panel={}
    for n,(m,a) in lookup.items():
        z=indicators(*np.stack(data[n],axis=1))
        for k,col in [('clean','by_task'),('safety','safety'),('timeout','timeout')]:
            assert z[k].sum((0,2)).tolist()==d['totals'][n][col]
        panel[m,a]=z
        if m=='sprint' and ages!=AGES:
            continue
        file=reference(m,a)
        past=json.loads(file.read_bytes())
        same(d,past,[n])
        if m=='sprint':
            same(d,past,[label(x,a) for x in ARMS])
        refs[file.name]=digest(file)
    slots=np.stack(slots)
    check_slots(slots)
    return d,panel,slots


def run(root,ages):
    d,panel,slots=collect(root,ages)
    pairs={}
    for left,right,n in FULL:
        if left not in ARMS and ages!=AGES:
            continue
        key=left+'_'+right
        pairs[key]={str(a):pair(panel[left,a],panel[right,a]) for a in ages if a<=72+n}
    d['pairs']=pairs
    file=Path('sprintPrecision76.json')
    assert digest(file)==PRIOR
    prior=json.loads(file.read_bytes())
    for key,row in pairs['price_plain'].items():
        assert row['clean']['net']==prior['difference'][key]
    d['files'][file.name]=PRIOR
    if ages==AGES:
        stats=analyze({k:v['clean'] for k,v in panel.items()},slots)
        for key,series in pairs.items():
            for a,r in series.items():
                assert np.isclose(stats['items'][key+'_'+a]['pp'],r['clean']['net']/1024)
                if key.startswith(('sprint_','price_')):
                    assert r==json.loads(reference('sprint',int(a)).read_bytes())['pairs'][key][a]
        for k,r in prior['stats']['items'].items():
            assert np.isclose(stats['items'][k]['pp'],r['pp'])
            assert np.isclose(stats['items'][k]['se'],r['se'])
        d['stats']=stats
    return d


if __name__=='__main__':
    torch.set_num_threads(2)
    ages=AGES if sys.argv[2]=='all' else (int(sys.argv[2]),)
    print(json.dumps(run(Path(sys.argv[1]),ages),allow_nan=False,indent=2))
