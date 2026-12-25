"""Check all five banks for both arms of the fixed proposal experiment."""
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
import fixed_source as fixed
from fixed_stats import analyze
from fixed_draw import TAGS,admitted
from fixed_gate import validate as proof
from state_risk import digest

AGES=tuple(range(73,81))
PLAIN,FORK=TAGS


def label(m,a):
    return fixed.key(72 if a<=76 else 76,m,a)


def points(ages):
    assert ages==AGES or (len(ages)==1 and ages[0] in AGES)
    return [(m,a) for a in ages for m in TAGS]


def reference(a):
    return Path(f'fixedPoint{a}.json')


def validate(train,ages,cfg,gate,parents):
    law=admitted(cfg)
    assert list(train)==[label(*k) for k in points(ages)]
    assert len({v['sha'] for v in train.values()})==len(train)
    fixed_fields={}
    for m,a in points(ages):
        base=train[label(PLAIN,a)]
        v=train[label(m,a)]
        leg=72 if a<=76 else 76
        count=(a-leg)*1000
        assert v['age']==a*1000 and v['entropy_on']==count and v['entropy_off']==0
        assert [z['at'] for z in v['changes']]==[x for x in (64000,128000) if x<=32*count]
        assert all(z['tv']==0. for z in v['changes'])
        assert len(v['initial'])==len(v['first'])==2
        assert len(v['buffers'])==2*len(v['changes'])
        assert v['gate']==gate and v['fit']==cfg['fit'] and v['fixed_law']==law['law']
        assert v['fixed_tag']==m and v['limit']==cfg['split_limit'] and v['rule']=='price'
        assert all(v[k]==base[k] for k in ('initial','first','center'))
        for key in ('parent','initial','first','pilot','receipt','center'):
            assert v[key]==fixed_fields.setdefault((leg,m,key),v[key])
        if leg==72:
            assert v['parent']==cfg['start'] and v['receipt']==base['receipt']
        else:
            assert v['parent']==parents[m] and (m==PLAIN)==(v['receipt']==base['receipt'])
    if ages==AGES:
        assert parents=={m:train[label(m,76)]['sha'] for m in TAGS}
    if ages[-1]>76:
        assert set(parents)==set(TAGS) and len(set(parents.values()))==2


def collect(root,ages):
    cfg=proof(fixed.HERE)
    f=fixed.HERE/fixed.GATE
    assert f.read_bytes()==(json.dumps(cfg,indent=1,allow_nan=False)+'\n').encode()
    admitted(cfg)
    gate=digest(f)
    lookup={label(m,a):(m,a) for m,a in points(ages)}
    paths={k:fixed.source(root,k) for k in lookup}
    train={k:x for k,(_,x) in paths.items()}
    refs={f.name:gate}
    parents={}
    if ages[-1]>76:
        p=reference(76)
        base=json.loads(p.read_bytes())
        verify(base)
        assert base['gate']==gate and base['settings']==cfg
        assert base['ages']==[76] and base['order']==[label(m,76) for m in TAGS]
        refs[p.name]=digest(p)
        parents={m:base['totals'][label(m,76)]['sha'] for m in TAGS}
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
            assert logs[n]['gpu']==fixed.device(n,seed)==[0,0,1,0,1][i]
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
    slots=np.stack(slots)
    check_slots(slots)
    return d,panel,slots


def paired(panel,ages):
    return {str(a):pair(panel[FORK,a],panel[PLAIN,a]) for a in ages}


def statistics(panel,slots,pairs):
    delta=np.stack([panel[FORK,a]['clean'].astype(np.int8)-panel[PLAIN,a]['clean']
                    for a in AGES],axis=-1)
    stats=analyze(delta,slots)
    for a,v in pairs.items():
        assert np.isclose(stats['rows'][a]['pp'],v['clean']['net']/1024)
    return stats


def run(root,ages):
    d,panel,slots=collect(root,ages)
    d['pairs']=pairs=paired(panel,ages)
    if ages==AGES:
        for a in ages:
            p=reference(a)
            past=json.loads(p.read_bytes())
            assert past['gate']==d['gate'] and past['settings']==d['settings']
            assert past['ages']==[a] and past['pairs']=={str(a):pairs[str(a)]}
            same(d,past,[label(m,a) for m in TAGS])
            d['files'][p.name]=digest(p)
        d['stats']=statistics(panel,slots,pairs)
    return d


if __name__=='__main__':
    torch.set_num_threads(2)
    ages=AGES if sys.argv[2]=='all' else (int(sys.argv[2]),)
    print(json.dumps(run(Path(sys.argv[1]),ages),allow_nan=False,indent=2))
