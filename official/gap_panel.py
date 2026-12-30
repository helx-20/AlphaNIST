"""Check supplemental CR checkpoints against matched sevenfold arms on paired trials."""
from pathlib import Path
import sys,json
import torch
import numpy as np
import steady_source as baseline
import seven_panel as controls
from hundred_source import digest,HERE
import force_panel as early
import gap_source as late
from five_banks import BANKS
from five_development import audit,five_log,summary
from fixed_five import STAMP,TASKS,verify
from global_suite import lanes
from grow_progress import same
from long_panel import indicators
from renew_report import pair
from replica_metric import check_slots

from force_panel import ENDS,detail,counts,transfers


def reasons(names,data,d,panel):
    truth={m:np.stack(data[n]) for m,n in zip(panel,names,strict=True)}
    legs={}
    for (m,x),n in zip(truth.items(),names,strict=True):
        q=counts(x)
        assert np.array_equal(x==0,panel[m]['clean'])
        assert np.array_equal((x>=1)&(x<=4),panel[m]['safety'])
        assert np.array_equal(x==5,panel[m]['timeout'])
        assert q.sum(0).tolist()==[20480]*5 and q[0].sum()==d['totals'][n]['success']
        legs[m]=q.tolist()
    pairs={}
    for a,b in [(a,b) for i,b in enumerate(truth) for a in list(truth)[:i]]:
        z=transfers(truth[a],truth[b])
        np.testing.assert_array_equal(np.sum(z,2).T,legs[a])
        np.testing.assert_array_equal(np.sum(z,1).T,legs[b])
        pairs[a+'_to_'+b]=z
    assert len(pairs)==len(d['comparisons'])==15
    return dict(order=ENDS,counts=legs,transfers=pairs)


BASE=controls.BASE
CODES=(*controls.CODES,'CR')
AGES=late.AGES
assert AGES==(93,94,95) and tuple(late.ARMS)==('forcefresh','forcestay')
origin=controls.origin
report=controls.report


def at(a,m):
    assert type(a) is int and a in AGES and m in CODES
    if m in controls.CODES:
        return controls.at(a,m)
    return late.key(origin(a),tuple(late.ARMS)[int(m=='CR')],a),late


def match(a,train,previous):
    k=origin(a)
    labels=[at(a,m)[0] for m in CODES]
    assert tuple(train)==(BASE,*labels) and len({v['sha'] for v in train.values()})==6
    assert len({train[n]['pilot'] for n in labels})==5
    assert train[BASE]['age']==84000 and train[BASE]['sha']==previous[BASE]['sha']
    controls.match(a,{n:train[n] for n in (BASE,*labels[:4])},previous)
    for m,n in zip(CODES[4:],labels[4:],strict=True):
        x=train[n]
        old=previous[early.at(k,m)[0] if k==92 else at(k,m)[0]]
        assert x['age']==a*1000 and x['parent']==old['sha'] and old['age']==k*1000
        assert (x['entropy_on'],x['entropy_off'])==((a-k)*1000,0)
        tag=tuple(late.ARMS)[int(m=='CR')]
        assert x['recovery'] is (m=='CR') and x['copies']==old['copies']==late.law(tag)['copies']
        assert x['dataset']==x['clock']==old['dataset']==tag
        assert x['copies']!=train[labels[1]]['copies']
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
    first=get(f'sevenPoint{a}.json')
    prior={k:dict(get('forcePoint92.json')[k],**get('sevenPoint92.json')[k]) for k in ['training']}
    src={n:homes[n].source(root,n) for n in names}
    train={n:d for n,(_,d) in src.items()}
    match(a,train,prior['training'])
    records=[]
    slots=[]
    data={n:[] for n in names}
    sub={n:[] for n in names}
    flags={n:[] for n in names}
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
            mode,raw_flags=detail(folder/(n+'.json'),row,data[n][-1])
            sub[n].append(mode)
            flags[n].append(raw_flags)
        records.append(dict(**rec,logs=logs))
        slots.append(slot)
    d=dict(machine='original',start=k*1000,at=a*1000,order=names,tasks=list(TASKS),trials=102400,slots=37530,
           manifest=STAMP,records=records,training=train,totals=summary(records,names),inputs=refs)
    verify(d)
    same(d,first,names[:5])
    assert d['totals'][BASE]['success']==101378
    panel={m:indicators(*np.stack(data[n],axis=1)) for m,n in zip(('start',*CODES),names,strict=True)}
    slots=np.stack(slots)
    check_slots(slots)
    for m,n in zip(panel,names,strict=True):
        for code,f in [('clean','by_task'),('safety','safety'),('timeout','timeout')]:
            assert panel[m][code].sum((0,2)).tolist()==d['totals'][n][f]
    d['comparisons']={x+'_'+y:pair(panel[x],panel[y])
                       for i,x in enumerate(panel) for y in list(panel)[:i]}
    d['target']={m:102400-d['totals'][n]['success']<=102 for m,n in zip(CODES,names[1:],strict=True)}
    d['reasons']=reasons(names,sub,d,panel)
    d['flags']={m:dict(zip(('force','outside','abnormal','abnormal_only','outside_no_force',
                                'goal_safety','force_outside'),np.sum(flags[n],0).tolist(),strict=True))
                for m,n in zip(panel,names,strict=True)}
    return d,panel,slots


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(collect(Path(sys.argv[1]),int(sys.argv[2]))[0],indent=2,allow_nan=False))
