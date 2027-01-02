"""Single-seed paired success rates at fixed original engine and fixed five evaluation banks."""
from pathlib import Path
import sys, json
import numpy as np
import torch
from ranked_scale import (make, KEY, ORIGINAL, RECORD, CARDS, SEEDS, BANKS, HERE,
                          ARMS, SCALE, AGES, CELLS, endpoint, metadata, digest)
from bend_panel import (released, verify, STAMP, TASKS, audit, five_log, summary, lanes,
                        indicators, check_slots, native)
from probe_stats import intervals
from pick_end_compare import draw_by_task

from clean_pair import classes
from clean_series import cell
import quiet_scale as prior

from native_panel import panel as prev, summarize

SEED = 970252
ORIGIN = '7278f56eafbc6d8ca375111cd40a1ab718e3bfbfbc0090688ea6f9e0c530dbc9'
FIVE,SIX = prior.FACTORS

REF={'n':KEY,'h':FIVE}
CONTROLS=('bn','gsn','gdpa')
ALL=(*ARMS,*CONTROLS)
PAIRING=tuple([(v,'origin') for v in ARMS]+[(v,'bn') for v in ARMS]+[
              ('gsza','gsn'),('gdza','gdpa'),('gqza','gqna'),('gqna','gdpa'),('gqza','gdza')])
assert len(PAIRING)==len(set(PAIRING))==13 and len(ALL)==7


def label(v,p,a):
    k='wide'+v+p+str(a)
    assert CELLS[k]==(v,p,a)
    return k


def panel(root,v,a):
    assert v in ARMS and a in AGES
    ORDER=(KEY,FIVE,label(v,'n',a),label(v,'h',a))
    assert digest(HERE/'bendPoint113.json')==RECORD
    ref = json.loads((HERE/'bendPoint113.json').read_bytes())
    verify(ref)
    path, case = native.source(root, KEY)
    assert case == ref['training'][KEY] and case['sha'] == ORIGINAL == digest(path)
    src = {KEY:(path, ORIGINAL, case['log'])}
    source = {KEY:RECORD}
    doc=HERE/'quietCheck136.json'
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
    y=np.empty((5,5,4096,4),dtype=np.int8)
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
             totals=summary(rows,list(models)), evidence=source, scale=dict(zip(ORDER,(1.,.5,1.,.5),strict=True)))
    assert verify(d) == verify(ref) and d['totals'][KEY] == ref['totals'][KEY]
    panel = {k:indicators(*np.stack(v,axis=1)) for k,v in data.items()}
    for name,w in panel.items():
        for code,f in [('clean','by_task'),('safety','safety'),('timeout','timeout')]:
            assert w[code].sum((0,2)).tolist() == d['totals'][name][f]
    for k in (KEY,FIVE):
        assert previous['totals'][k]==d['totals'][k]
    ok=np.stack([v['clean'] for v in panel.values()],axis=-1)
    assert np.array_equal(ok,y==0)

    counts={name:[np.bincount(t.ravel(),minlength=4).tolist() for t in z.transpose(1,0,2)]
            for name,z in zip(ORDER,np.moveaxis(y,-1,0),strict=True)}
    detail={p:summarize(y[...,i],y[...,i+2]) for i,p in enumerate(SCALE)}
    for i,p in enumerate(SCALE):
        assert d['totals'][ORDER[i+2]]['success']-d['totals'][ORDER[i]]['success']==detail[p]['change'][0]
    assert released(metadata(ORDER[2]))['train']==released(metadata(ORDER[3]))['train']
    return dict(**d,detail=detail,classes=['success','force','other','timeout'],counts=counts),slots,y


def selection(six):
    if not six:
        return ALL,PAIRING
    # After the change to a 0.4x training policy only the already launched
    # single and double pools remain in the original-noise training comparison.
    keep=tuple(v for v in ALL if v not in ('gqna','gqza'))
    pairs=tuple((v,w) for v,w in PAIRING if v in keep and (w=='origin' or w in keep))
    assert len(keep)==5 and len(pairs)==6
    return keep,pairs


def contrast(data,slots,p,reps=5000,six=False):
    group,pairs=selection(six)
    assert p in SCALE and set(data)=={(a,v) for a in AGES for v in group}
    diffs,details={},{}
    i=list(SCALE).index(p)
    z=next(iter(data.values()))[...,i]
    assert all(x.shape==(*slots.shape,4) and np.array_equal(x[...,i],z) for x in data.values())
    for a in AGES:
        for left,right in pairs:
            x=data[a,left][...,i+2]
            y=z if right=='origin' else data[a,right][...,i+2]
            k=f'{a}_{left}_{right}'
            diffs[k]=(x==0).astype(np.int8)-(y==0)
            details[k]=summarize(y,x)
    assert len(diffs)==(18 if six else 39)
    values=np.stack(list(diffs.values()),axis=-1)
    boot=draw_by_task(values,slots,reps,SEED).mean(0)
    pts=dict(zip(diffs,values.mean((0,1,2))*100,strict=True))
    sims=dict(zip(diffs,boot.T,strict=True))
    assert all(abs(pts[k]*1024-details[k]['change'][0])<1.e-8 for k in diffs)
    return dict(seed=SEED,draws=reps,p=p,order=list(diffs),detail=details,
                **intervals(pts,sims,tuple(diffs)))


def compare(root,six=False):
    group,_=selection(six)
    data,proof={},{}
    slots=None
    for a in AGES:
        for v in group:
            main=v in ARMS
            r,s,y=(panel if main else prev)(root,v,a)
            if slots is None: slots=s
            assert np.array_equal(s,slots)
            f=Path(f'widePoint97{v}{a}.json' if main else f'point140{v}{a}.json')
            assert r==released(f)
            proof[f.name]=digest(f)
            data[a,v]=y
    return dict(proof=proof,scales={p:contrast(data,slots,p,six=six) for p in SCALE})


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    if len(sys.argv)==4:
        d=panel(root,sys.argv[2],int(sys.argv[3]))[0]
    else:
        assert sys.argv[2:] in ([],['six'])
        d=compare(root,len(sys.argv)==3)
    print(json.dumps(d,indent=2,allow_nan=False))
