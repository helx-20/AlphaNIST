"""Single-seed paired success rates at fixed original engine and fixed five evaluation banks."""
from pathlib import Path
import sys, json
import numpy as np
import torch
from even_scale import (make, KEY, ORIGINAL, RECORD, CARDS, SEEDS, BANKS, HERE,
                          ARMS, SCALE, AGES, CELLS, endpoint, metadata, digest)
from bend_panel import (released, verify, STAMP, TASKS, audit, five_log, summary, lanes,
                        indicators, check_slots, native)
from probe_stats import intervals
from pick_end_compare import draw_by_task

from clean_pair import classes
from clean_series import cell
import quiet_scale as prior

from native_panel import summarize
import fine_scale, forty_panel, native_panel, ranked_panel

SEED = 970275
ORIGIN = '7278f56eafbc6d8ca375111cd40a1ab718e3bfbfbc0090688ea6f9e0c530dbc9'
FIVE,SIX = prior.FACTORS

FOUR=forty_panel.FOUR
PAIRS=(('gqea','gqna'),('gqea','gdna'),('gqna','gdna'),('gqea','origin'),('gqea','bn'))


def label(v,p,a):
    k='even'+v+p+str(a)
    assert CELLS[k]==(v,p,a)
    return k


def panel(root,v,a):
    assert v in ARMS and a in AGES
    ORDER=(KEY,FIVE,FOUR,*(label(v,p,a) for p in SCALE))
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
    fine=HERE/'fineCheck139.json'
    assert digest(fine)==forty_panel.ORIGIN
    old4=json.loads(fine.read_bytes())
    assert verify(old4)==verify(ref)
    for k in ORDER[1:]:
        mod=fine_scale if k==FOUR else prior
        old=k in mod.FACTORS
        f=mod.metadata(k) if old else metadata(k)
        rec=released(f)
        assert rec==(mod.make(root,k) if old else make(root,k))
        src[k]=((mod.endpoint if old else endpoint)(root,k),rec['sha'],digest(f))
        source[k]=digest(f)
        if old:
            assert digest(f)==(old4 if k==FOUR else previous)['evidence'][k]
    assert tuple(src)==ORDER
    y=np.empty((5,5,4096,6),dtype=np.int8)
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
            if k in (KEY,FIVE,FOUR):
                old=(old4 if k==FOUR else previous)['records'][j]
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
             totals=summary(rows,list(models)), evidence=source, scale=dict(zip(ORDER,(1.,.5,.4,1.,.5,.4),strict=True)))
    assert verify(d) == verify(ref) and d['totals'][KEY] == ref['totals'][KEY]
    panel = {k:indicators(*np.stack(v,axis=1)) for k,v in data.items()}
    for name,w in panel.items():
        for code,f in [('clean','by_task'),('safety','safety'),('timeout','timeout')]:
            assert w[code].sum((0,2)).tolist() == d['totals'][name][f]
    for k in (KEY,FIVE):
        assert previous['totals'][k]==d['totals'][k]
    assert old4['totals'][FOUR]==d['totals'][FOUR]
    ok=np.stack([v['clean'] for v in panel.values()],axis=-1)
    assert np.array_equal(ok,y==0)

    counts={name:[np.bincount(t.ravel(),minlength=4).tolist() for t in z.transpose(1,0,2)]
            for name,z in zip(ORDER,np.moveaxis(y,-1,0),strict=True)}
    detail={p:summarize(y[...,i],y[...,i+3]) for i,p in enumerate(SCALE)}
    for i,p in enumerate(SCALE):
        assert d['totals'][ORDER[i+3]]['success']-d['totals'][ORDER[i]]['success']==detail[p]['change'][0]
    assert all(released(metadata(k))['train']==released(metadata(ORDER[3]))['train'] for k in ORDER[4:])
    return dict(**d,detail=detail,classes=['success','force','other','timeout'],counts=counts),slots,y


def joint(z,slots,reps=5000):
    assert set(z)=={'gqea','gqna','gdna','origin','bn'}
    assert all(y.shape==(*slots.shape,3) and y.dtype==np.int8 and np.isin(y,[0,1,2,3]).all() for y in z.values())
    defs={}
    details={}
    for s,t in PAIRS:
        for i,p in enumerate(SCALE):
            key=s+'_'+t+'_'+p
            a,b=z[t][...,i],z[s][...,i]
            details[key]=summarize(a,b)
            defs[key]=(b==0).astype(np.int8)-(a==0)
            assert defs[key].sum()==details[key]['change'][0]
    assert len(defs)==15
    for p in SCALE:
        assert np.array_equal(defs['gqea_gdna_'+p],defs['gqea_gqna_'+p]+defs['gqna_gdna_'+p])
    rows=np.stack(list(defs.values()),axis=-1)
    boot=draw_by_task(rows,slots,reps,SEED).mean(0)
    pts=dict(zip(defs,rows.mean((0,1,2))*100.,strict=True))
    sims=dict(zip(defs,boot.T,strict=True))
    counts={k:[np.bincount(x.ravel(),minlength=4).tolist() for x in np.moveaxis(y,-1,0)] for k,y in z.items()}
    return dict(seed=SEED,draws=reps,order=list(defs),detail=details,counts=counts,**intervals(pts,sims,tuple(defs)))


def combine(root):
    a=115
    d,slots,raw=panel(root,'gqea',a)
    path=Path('evenPoint97gqea115.json')
    assert released(path)==d
    hashes={path.name:digest(path)}
    data={'origin':raw[...,:3],'gqea':raw[...,3:]}
    for v in ('gqna','gdna','bn'):
        normal=v in ('gdna','bn')
        engine=native_panel if normal else ranked_panel
        old,s,x=engine.panel(root,v,a)
        r,k,y=forty_panel.panel(root,v,a)
        assert np.array_equal(k,s) and np.array_equal(k,slots)
        u=Path(f'point140{v}{a}.json' if normal else f'widePoint97{v}{a}.json')
        h=Path(f'fortyPoint140{v}{a}.json')
        assert old==released(u) and r==released(h)
        assert old['manifest']==r['manifest']==d['manifest'] and r['trials']==old['trials']==102400
        assert np.array_equal(y[...,0],x[...,0])
        assert np.array_equal(x[...,:2],raw[...,:2]) and np.array_equal(y[...,1],raw[...,2])
        assert released(Path(r['order'][2]+'.json'))['train']==released(Path(old['order'][2]+'.json'))['train']
        for f in (h,u):hashes[f.name]=digest(f)
        data[v]=np.stack([x[...,2],x[...,3],y[...,2]],axis=-1)
    return dict(hashes=hashes,**joint(data,slots))


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    if len(sys.argv)==4:
        d=panel(root,sys.argv[2],int(sys.argv[3]))[0]
    else:
        assert len(sys.argv)==2
        d=combine(root)
    print(json.dumps(d,indent=2,allow_nan=False))
