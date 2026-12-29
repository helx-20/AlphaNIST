"""Same origin and same evaluation device for old and new arms, all five banks."""
from pathlib import Path
import sys,json
import torch
import numpy as np
import hundred_panel as controls
from hundred_source import digest,HERE
import midway_source as early
from five_banks import BANKS
from five_development import audit,five_log,summary
from fixed_five import STAMP,TASKS,verify
from global_suite import lanes
from long_panel import indicators
from renew_report import pair
from replica_metric import check_slots

CODES=('P','MR','E','Z')
AGES=tuple(range(85,89))
report=controls.report


def at(a,m):
    assert type(a) is int and a in AGES and m in CODES
    if m in controls.CODES:
        return controls.at(a,m)
    tag={'E':'shorthalf','Z':'shortboth'}[m]
    return early.key(84,tag,a),early


def match(a,train,previous,codes):
    assert a in AGES and codes in (CODES[:3],CODES)
    labels=[at(a,m)[0] for m in codes]
    assert list(train)==labels and len({v['sha'] for v in train.values()})==len(labels)
    assert len({train[n]['pilot'] for n in labels})==len(labels)
    assert previous[controls.BASE]['age']==84000
    for n in labels[:2]:
        assert train[n]==previous[n]
    for n in labels[2:]:
        x=train[n]
        assert x['age']==a*1000 and x['parent']==previous[controls.BASE]['sha']
        assert (x['entropy_on'],x['entropy_off'])==((a-84)*1000,0)
        assert x['recovery'] is True and x['copies']==early.DIGEST
        assert x['assignment']==n[3:-2] and x['dataset']=='mildbag'
        for key in ('age','first','parent','initial','receipt','copies'):
            assert x[key]==train[labels[1]][key]


def collect(root,a,extra):
    assert type(extra) is bool
    codes=CODES if extra else CODES[:3]
    labels=[at(a,m)[0] for m in codes]
    refs={}
    def get(f):
        result=report(f)
        refs[f]=digest(Path(f))
        return result
    first=get(f'hundredPoint{a}.json')
    src={n:h.source(root,n) for n,h in map(lambda m:at(a,m),codes)}
    train={n:d for n,(_,d) in src.items()}
    match(a,train,first['training'],codes)
    records=[]
    slots=[]
    data={n:[] for n in labels}
    for i,(seed,stamp) in enumerate(BANKS.items()):
        folder=root/'fiveBanks'/str(seed)
        assert digest(folder/'bank.pt')==stamp
        models={n:(early.evaluation(a,m,seed),src[n][0]) for n,m in zip(labels,codes,strict=True)}
        rec,raw,slot=audit(folder,seed,models)
        logs={}
        for n,(stem,model) in models.items():
            row=rec['models'][n]
            assert row['sha']==train[n]['sha']
            logs[n]=five_log('original',stem,seed,row,model,train[n]['log'],folder)
            assert logs[n]['gpu']==1
            if n in labels[:2]:
                old=first['records'][i]
                assert old['seed']==seed
                if old['logs'][n]['gpu']==1:
                    assert stem==n and logs[n]==old['logs'][n] and row==old['models'][n]
                else:
                    assert stem!=n and row['record']!=old['models'][n]['record']
            data[n].append(lanes(folder/(stem+'.json'),row,raw[n]))
        records.append(dict(**rec,logs=logs,files={n:v[0] for n,v in models.items()}))
        slots.append(slot)
    d=dict(machine='original',start=84000,at=a*1000,order=labels,codes=list(codes),tasks=list(TASKS),
           trials=102400,slots=37530,manifest=STAMP,records=records,training=train,totals=summary(records,labels),
           inputs=refs)
    verify(d)
    panel={m:indicators(*np.stack(data[n],axis=1)) for m,n in zip(codes,labels,strict=True)}
    slots=np.stack(slots)
    check_slots(slots)
    for m,n in zip(panel,labels,strict=True):
        for code,f in [('clean','by_task'),('safety','safety'),('timeout','timeout')]:
            assert panel[m][code].sum((0,2)).tolist()==d['totals'][n][f]
    d['comparisons']={x+'_'+y:pair(panel[x],panel[y])
                       for i,x in enumerate(panel) for y in list(panel)[:i]}
    d['target']={m:102400-d['totals'][n]['success']<=102 for m,n in zip(codes,labels,strict=True)}
    if extra:
        early_result=get(f'midwayPoint{a}.json')
        for r,q in zip(records,early_result['records'],strict=True):
            for name in labels[:3]:
                for key in ('models','logs','files'):
                    assert r[key][name]==q[key][name]
    return d,panel,slots


if __name__=='__main__':
    torch.set_num_threads(2)
    assert sys.argv[3] in ('early','both')
    print(json.dumps(collect(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3]=='both')[0],indent=2,allow_nan=False))
