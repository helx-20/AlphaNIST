"""Reopen 113-114k raw trials, pair all four methods within the original bank and lane."""
from pathlib import Path
import sys,json
import numpy as np
import torch
import caprun_source as native
import bend_source
import caprun_scale as six
from caprun_source import AGES,BASE,RECEIPT,VERSION,HERE,digest
from five_banks import BANKS
from five_development import audit,five_log,summary
from fixed_five import STAMP,TASKS,verify
from dose_source import STD
from state_risk import load
from global_suite import lanes
from long_panel import indicators
from renew_report import pair
from replica_metric import check_slots
from pick_bracket import compare


CODES=('R','W','L','U')
ARMS=native.ARMS
PINS={113:'a2fa7a33fbc36a6dd3197b04c8227732bd5a95b689f6673baef704842a32d8a0',
      114:'28110de359efa512c41850ddd5cc40812dd97c87c2b156abd43734735c494432'}


def released(f,h=None):
    ref=HERE/f.name
    assert digest(f)==digest(ref)
    if h is not None:
        assert digest(ref)==h
    return json.loads(ref.read_bytes())


def label(m,a):
    assert m in ARMS and type(a)is int and a in AGES
    return native.key(BASE,m,a)


def confirm(a,train):
    assert list(train)==[label(m,a) for m in ARMS]
    assert len({v['sha'] for v in train.values()})==4
    base=next(iter(train.values()))
    assert len({v['pilot'] for v in train.values()})==4
    starts={}
    for m,z in zip(ARMS,train.values(),strict=True):
        assert z['age']==a*1000 and z['entropy_off']==0 and z['entropy_on']==1000*(a-BASE)
        assert z['dataset']==m and z['receipt']==RECEIPT
        for k in ('initial','first','parent','initial_lr','initial_table','initial_risk'):
            assert z[k]==base[k]
        assert z['code']==(VERSION if m in native.NEW else bend_source.VERSION)
        f=HERE/f'{m.capitalize()}GrowplainS94U36.json'
        assert digest(f)==z['pilot']
        pre=json.loads(f.read_bytes())
        assert pre['method']==m and pre['parent']==z['parent']
        assert pre['rng_base']['ordinary']==digest(HERE/'StepwiseGrowplainS94U4000.json')
        starts[m]=pre['actions']
    return {m:compare(starts[ARMS[0]],starts[m],94,True,True) for m in ARMS[1:]}


def obtain(root,a,scaled):
    # Original panel only authenticates bank and trial identity, never supplies an outcome.
    ref=released(Path(f'roadPoint{a}.json'),PINS[a])
    home={label(m,a):native for m in ARMS}
    if not scaled:
        src={n:native.source(root,n) for n in home}
        train={n:v for n,(_,v) in src.items()}
        rng=confirm(a,train)
        ref_file=Path(f'bendPoint{a}.json')
        previous=released(ref_file)
        assert previous['at']==a*1000 and previous['scale']==1.
        assert verify(previous)==verify(ref)
        for m in bend_source.ARMS:
            n=label(m,a)
            assert json.loads(json.dumps(train[n]))==previous['training'][n]
        paths={n:(p,v['sha'],v['log']) for n,(p,v) in src.items()}
        sd={}
        for n,(p,_,_) in paths.items():
            u=load(p)['actor_state_dict'][STD]
            assert u.shape==(8,) and torch.isfinite(u).all() and (u>0).all()
            sd[n]=u.tolist()
        return paths,home,ref,dict(training=train,starts=rng,sigma=sd)
    assert a==114
    raw=Path('caprunPoint114.json')
    d=released(raw)
    assert d['at']==a*1000 and d['scale']==1. and d['order']==list(home)
    verify(d)
    paths={}
    files={raw.name:digest(raw)}
    for m,n in zip(ARMS,home,strict=True):
        lib=six
        k='j97'+m+'114'
        f=lib.metadata(k)
        data=released(f)
        assert data==lib.make(root,m+'114',False)
        model=data['models'][k]
        assert model['source']==d['totals'][n]['sha'] and model['name']==n
        assert data['train']==d['training'][n] and model['multiplier']==.6 and model['gpu']==[1]*5
        paths[k]=(lib.endpoint(root,k),model['sha'],digest(f))
        assert data['probe'][k]['sigma']==d['sigma'][n]
        files[f.name]=digest(f)
    return paths,home,ref,dict(files=files)


def collect(root,index):
    assert index=='six' or type(index)is int and index in AGES
    scaled=index=='six'
    a=114 if scaled else index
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
           manifest=STAMP,records=records,totals=summary(records,names),reference=PINS[a],runtime='cu126-warp12',scale=.6 if scaled else 1.,**meta)
    assert verify(d)==verify(ref)
    if not scaled:
        f=Path(f'bendPoint{a}.json')
        prior=released(f)
        d['control_file']=digest(f)
        for m in bend_source.ARMS:
            n=label(m,a)
            assert d['totals'][n]==prior['totals'][n]
            for orig,seen in zip(prior['records'],d['records'],strict=True):
                assert orig['models'][n]==seen['models'][n]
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
