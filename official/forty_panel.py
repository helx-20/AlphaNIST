"""Single-seed paired success rates at fixed original engine and fixed five evaluation banks."""
from pathlib import Path
import sys, json
import numpy as np
import torch
from forty_scale import (make, KEY, ORIGINAL, RECORD, CARDS, SEEDS, BANKS, HERE,
                          ARMS, SCALE, AGES, CELLS, endpoint, metadata, digest)
from bend_panel import (released, verify, STAMP, TASKS, audit, five_log, summary, lanes,
                        indicators, check_slots, native)
from probe_stats import intervals
from pick_end_compare import draw_by_task

from clean_pair import classes
from clean_series import cell
import fine_scale as prior
import native_panel, ranked_panel
from forty_scale import small,big

SEED = 140261
ORIGIN = 'da2ebcde89cb6db0adf3cbe0e0736e93106dc7aa00be97359489177c7ceae96c'
FOUR='finefour113'


def label(v,a):
    k='forty'+v+'f'+str(a)
    assert CELLS[k]==(v,'f',a)
    return k


def summarize(a,b):
    x=cell(a.ravel(),b.ravel())
    x['by_task']={name:cell(a[:,t].ravel(),b[:,t].ravel()) for t,name in enumerate(TASKS)}
    x['by_bank']=((b==0).sum((1,2))-(a==0).sum((1,2))).tolist()
    assert np.array_equal(np.sum([v['matrix'] for v in x['by_task'].values()],axis=0),x['matrix'])
    assert x['change'][0]==sum(x['by_bank'])==x['saved']-x['lost']
    return x


def panel(root,v,a):
    assert v in ARMS and a in AGES
    ORDER=(KEY,FOUR,label(v,a))
    assert digest(HERE/'bendPoint113.json')==RECORD
    ref = json.loads((HERE/'bendPoint113.json').read_bytes())
    verify(ref)
    path, case = native.source(root, KEY)
    assert case == ref['training'][KEY] and case['sha'] == ORIGINAL == digest(path)
    src = {KEY:(path, ORIGINAL, case['log'])}
    source = {KEY:RECORD}
    doc=HERE/'fineCheck139.json'
    assert digest(doc)==ORIGIN
    previous=json.loads(doc.read_bytes())
    assert verify(previous)==verify(ref)
    for k in ORDER[1:]:
        old=k in prior.FACTORS
        f=prior.metadata(k) if old else metadata(k)
        rec=released(f)
        assert rec==(prior.make(root,k) if old else make(root,k))
        src[k]=((prior.endpoint if old else endpoint)(root,k),rec['sha'],digest(f))
        source[k]=digest(f)
        if old:
            assert digest(f)==previous['evidence'][k]
    assert tuple(src)==ORDER
    y=np.empty((5,5,4096,3),dtype=np.int8)
    models = {n:(n,path) for n,(path,_,_) in src.items()}
    data = {n:[] for n in models}
    rows, slots = [], []
    for j,seed in enumerate(SEEDS):
        folder = root/'fiveBanks'/str(seed)
        assert digest(folder/'bank.pt') == BANKS[seed]
        rec,raw,index = audit(folder,seed,models)
        assert rec['models'][KEY] == ref['records'][j]['models'][KEY]
        logs = {}
        for k,(path,sha,log) in src.items():
            row = rec['models'][k]
            assert row['sha'] == sha
            logs[k] = five_log('original',k,seed,row,path,log,folder)
            assert logs[k]['gpu'] == CARDS[j]
            f=folder/(k+'.json')
            data[k].append(lanes(f,row,raw[k]))
            if k in previous['order']:
                old=previous['records'][j]
                assert old['models'][k]==row and old['logs'][k]==logs[k]
            trials=json.loads(f.read_bytes())['trials']
            assert all(t['seed']==seed+q and t['factor']==.9 and not t['excluded'] and
                       t['initial']==rec['initial'][q] and t['lane']==list(range(2560))
                       for q,t in enumerate(trials))
            sig=[(t['slots'],t['task'],t['flags']) for t in trials]
            if k==KEY: fixed=sig
            assert fixed==sig
            raw_y=np.asarray([t['outcome'] for t in trials])
            assert raw_y.shape==(8,2560,5)
            y[j,...,ORDER.index(k)]=classes(raw_y.reshape(-1,5)).reshape(8,5,512).transpose(1,0,2).reshape(5,4096)
        assert logs[KEY] == ref['records'][j]['logs'][KEY]
        rows.append(dict(**rec,logs=logs))
        slots.append(index)
    slots = np.stack(slots)
    check_slots(slots)
    d = dict(machine='original', at=a*1000, arm=v, order=list(models), tasks=list(TASKS),
             trials=slots.size, slots=37530, manifest=STAMP, records=rows,
             totals=summary(rows,list(models)), evidence=source, scale=dict(zip(ORDER,(1.,.4,.4),strict=True)))
    assert verify(d) == verify(ref) and d['totals'][KEY] == ref['totals'][KEY]
    panel = {k:indicators(*np.stack(v,axis=1)) for k,v in data.items()}
    for name,w in panel.items():
        for code,f in [('clean','by_task'),('safety','safety'),('timeout','timeout')]:
            assert w[code].sum((0,2)).tolist() == d['totals'][name][f]
    for k in (KEY,FOUR):
        assert previous['totals'][k]==d['totals'][k]
    ok=np.stack([v['clean'] for v in panel.values()],axis=-1)
    assert np.array_equal(ok,y==0)

    counts={name:[np.bincount(t.ravel(),minlength=4).tolist() for t in z.transpose(1,0,2)]
            for name,z in zip(ORDER,np.moveaxis(y,-1,0),strict=True)}
    detail=summarize(y[...,1],y[...,2])
    assert d['totals'][FOUR]['success']==102148 and d['totals'][ORDER[-1]]['success']-102148==detail['change'][0]
    return dict(**d,detail=detail,classes=['success','force','other','timeout'],counts=counts),slots,y


def selection(six):
    if six=='four':
        keys=tuple(native_panel.ARMS)
        assert len(keys)==4 and set(keys)<=set(ARMS)
        return keys
    if not six:
        return tuple(ARMS)
    keys=tuple(v for v in ARMS if v not in ('gqna','gqza'))
    assert len(keys)==6
    return keys


def joint(z,slots,reps=5000,six=False):
    keys=selection(six)
    assert set(z)=={(v,a) for v in keys for a in AGES}
    # Native, half, forty at the source followed by exactly the same order at each checkpoint.
    base=next(iter(z.values()))[...,:3]
    assert all(y.shape==(*slots.shape,6) and np.array_equal(y[...,:3],base) for y in z.values())
    assert all(y.dtype==np.int8 and np.isin(y,[0,1]).all() for y in z.values())
    defs={}
    for v in keys:
        for a in AGES:
            n,h,f,x,y,t=np.moveaxis(z[v,a],-1,0)
            key=f'{v}_{a}_'
            defs[key+'origin']=t-f
            defs[key+'half']=t-y
            defs[key+'half_change']=t-y-(f-h)
            defs[key+'raw_change']=t-x-(f-n)
        defs[v+'_tail']=z[v,120][...,5]-z[v,115][...,5]
        assert np.array_equal(defs[v+'_tail'],defs[v+'_120_origin']-defs[v+'_115_origin'])
    assert len(defs)==9*len(keys)
    rows=np.stack(list(defs.values()),axis=-1)
    # Interactions can equal +/-2. Both terms must see the same resampled slots and denominators.
    assert np.abs(rows).max()<=2
    first=rows.clip(-1,1)
    second=rows-first
    boot=(draw_by_task(first,slots,reps,SEED)+draw_by_task(second,slots,reps,SEED)).mean(0)
    pts=dict(zip(defs,rows.mean((0,1,2))*100.,strict=True))
    sims=dict(zip(defs,boot.T,strict=True))
    return dict(seed=SEED,draws=reps,order=list(defs),**intervals(pts,sims,tuple(defs)))


def combine(root,six=False):
    keys=selection(six)
    data,hashes={},{}
    ref=None
    for v in keys:
        normal=v in small.ARMS
        engine=native_panel if normal else ranked_panel
        for a in AGES:
            prior_file=Path(f'point140{v}{a}.json' if normal else f'widePoint97{v}{a}.json')
            here=Path(f'fortyPoint140{v}{a}.json')
            old,s,x=engine.panel(root,v,a)
            r,k,y=panel(root,v,a)
            if ref is None:ref=s
            assert np.array_equal(k,s) and np.array_equal(k,ref)
            assert old==released(prior_file) and r==released(here)
            assert old['manifest']==r['manifest'] and r['trials']==old['trials']==102400
            assert old['scale'][old['order'][2]]==1. and old['scale'][old['order'][3]]==.5
            assert np.array_equal(y[...,0],x[...,0])
            assert released(metadata(label(v,a)))['train']==released(Path(old['order'][2]+'.json'))['train']
            for p in (prior_file,here):hashes[p.name]=digest(p)
            data[v,a]=(np.stack([x[...,0],x[...,1],y[...,1],x[...,2],x[...,3],y[...,2]],axis=-1)==0).astype(np.int8)
    return dict(hashes=hashes,**joint(data,ref,six=six))


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    if len(sys.argv)==4:
        d=panel(root,sys.argv[2],int(sys.argv[3]))[0]
    else:
        assert sys.argv[2:] in ([],['six'],['four'])
        d=combine(root,sys.argv[2] if len(sys.argv)==3 else False)
    print(json.dumps(d,indent=2,allow_nan=False))
