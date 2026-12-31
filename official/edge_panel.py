"""Reopen 113-116k raw trials, pair all three methods within the original bank and lane."""
from pathlib import Path
import sys,json
import numpy as np
import torch
import road_source as control
import road_scale as old
import edge_source as native
import edge_scale as six
from edge_source import AGES,BASE,RECEIPT,VERSION,HERE,digest
from five_banks import BANKS
from five_development import audit,five_log,summary
from fixed_five import STAMP,TASKS,verify
from grow_progress import same
from global_suite import lanes
from long_panel import indicators
from renew_report import pair
from replica_metric import check_slots
from pick_bracket import compare


CODES=('L','N','A')
ARMS=(*native.ARMS,'stepwise')
PINS={113:'a2fa7a33fbc36a6dd3197b04c8227732bd5a95b689f6673baef704842a32d8a0',
      114:'28110de359efa512c41850ddd5cc40812dd97c87c2b156abd43734735c494432',
      115:'8a9dcc2eee65708b706a461b305ffceec746d9af13e07400b16ba90f7cb866c9',
      116:'122f013ad8d88603726b1a167c9da533974f35c3c4434c68dc82dd495aff14b6',
      'six':'84a9650f6cc26666fa6c61ad0324bc615cf4e8e2df7d32c09a7a1f52687bcd88'}


def released(f,h=None):
    ref=HERE/f.name
    assert digest(f)==digest(ref)
    if h is not None:
        assert digest(ref)==h
    return json.loads(ref.read_bytes())


def label(m,a):
    assert m in ARMS and type(a)is int and a in AGES
    return (control if m=='stepwise' else native).key(BASE,m,a)


def confirm(a,train):
    assert list(train)==[label(m,a) for m in ARMS]
    assert len({v['sha'] for v in train.values()})==3
    left,near,base=train.values()
    for m,z in zip(ARMS,train.values(),strict=True):
        assert z['age']==a*1000 and z['entropy_off']==0 and z['entropy_on']==1000*(a-BASE)
        assert z['dataset']==m and z['receipt']==RECEIPT
        for k in ('initial','first','parent','initial_lr','initial_table','initial_risk'):
            assert z[k]==base[k]
    assert left['code']==near['code']==VERSION and left['pilot']!=near['pilot']
    ref=json.loads((HERE/'StepwiseGrowplainS94U4000.json').read_bytes())
    starts={}
    for m,z in zip(ARMS,train.values(),strict=True):
        path=HERE/f'{m.capitalize()}GrowplainS94U36.json'
        assert digest(path)==z['pilot']
        pre=json.loads(path.read_bytes())
        assert pre['reference']['recovery']==m and pre['start']==ref['start']==z['parent']
        assert pre['code']==z['code'] and pre['age']==112036 and pre['solver_faults']==0
        starts[m]=compare(ref['actions'],pre['actions'],94,False,True)
    return starts


def obtain(root,a,scaled):
    axis=a if not scaled else 'six'
    previous=Path(f'roadPoint{a}.json' if not scaled else 'roadScaleCheck116.json')
    ref=released(previous,PINS[axis])
    home={label(m,a):control if m=='stepwise' else native for m in ARMS}
    if not scaled:
        src={n:home[n].source(root,n) for n in home}
        train={n:v for n,(_,v) in src.items()}
        rng=confirm(a,train)
        paths={n:(p,v['sha'],v['log']) for n,(p,v) in src.items()}
        assert train[label('stepwise',a)]==ref['training'][label('stepwise',a)]
        return paths,home,ref,dict(training=train,starts=rng)
    assert a==116
    raw=Path('edgePoint116.json')
    d=released(raw)
    assert d['at']==a*1000 and d['scale']==1. and d['order']==list(home)
    verify(d)
    paths={}
    files={raw.name:digest(raw)}
    for m,n in zip(ARMS,home,strict=True):
        lib=old if m=='stepwise' else six
        k=('v117' if lib==old else 'h97')+m+'116'
        f=lib.metadata(k)
        data=released(f)
        assert data==lib.make(root,m+'116',False)
        model=data['models'][k]
        assert model['source']==d['totals'][n]['sha'] and model['name']==n
        assert data['train']==d['training'][n] and model['multiplier']==.6 and model['gpu']==[1]*5
        paths[k]=(lib.endpoint(root,k),model['sha'],digest(f))
        files[f.name]=digest(f)
    return paths,home,ref,dict(files=files)


def collect(root,index):
    assert index=='six' or type(index)is int and index in AGES
    scaled=index=='six'
    a=116 if scaled else index
    src,home,ref,meta=obtain(root,a,scaled)
    names=list(src)
    records=[]
    slots=[]
    data={n:[] for n in names}
    models={n:(n,path) for n,(path,_,_) in src.items()}
    for seed,stamp in BANKS.items():
        folder=root/'fiveBanks'/str(seed)
        assert digest(folder/'bank.pt')==stamp
        rec,raw,slot=audit(folder,seed,models)
        logs={}
        for n in names:
            path,sha,log=src[n]
            row=rec['models'][n]
            assert row['sha']==sha
            logs[n]=five_log('original',n,seed,row,path,log,folder)
            expected=1 if scaled else home[n].device(n,seed)
            assert logs[n]['gpu']==expected==(1 if scaled else native.device(names[0],seed))
            data[n].append(lanes(folder/(n+'.json'),row,raw[n]))
        records.append(dict(**rec,logs=logs))
        slots.append(slot)
    d=dict(machine='original',start=112000,at=a*1000,order=names,tasks=list(TASKS),trials=102400,slots=37530,
           manifest=STAMP,records=records,totals=summary(records,names),control=PINS[index],scale=.6 if scaled else 1.,**meta)
    assert verify(d)==verify(ref)
    base=names[-1]
    if not scaled:
        same(d,ref,[base])
    else:
        assert d['totals'][base]==ref['totals'][base]
        for row,oldrow in zip(records,ref['records'],strict=True):
            for q in ('logs','models'):
                assert row[q][base]==oldrow[q][base]
    panel={m:indicators(*np.stack(data[n],axis=1)) for m,n in zip(CODES,names,strict=True)}
    slots=np.stack(slots)
    check_slots(slots)
    for m,n in zip(panel,names,strict=True):
        for code,f in [('clean','by_task'),('safety','safety'),('timeout','timeout')]:
            assert panel[m][code].sum((0,2)).tolist()==d['totals'][n][f]
    d['comparisons']={x+'_'+y:pair(panel[x],panel[y]) for i,x in enumerate(panel) for y in list(panel)[i+1:]}
    d['target']={m:102400-d['totals'][n]['success']<=102 for m,n in zip(CODES,names,strict=True)}
    return d,panel,slots


if __name__=='__main__':
    torch.set_num_threads(2)
    index=sys.argv[2]
    result=collect(Path(sys.argv[1]),'six' if index=='six' else int(index))[0]
    print(json.dumps(result,indent=2,allow_nan=False))
