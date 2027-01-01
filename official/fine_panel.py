"""Same-policy paired success rates at fixed original engine and fixed five evaluation banks."""
from pathlib import Path
import sys, json
import numpy as np
import torch
from fine_scale import (make, KEY, ORIGINAL, RECORD, CARDS, SEEDS, BANKS, HERE,
                         FACTORS, endpoint, metadata, digest)
from bend_panel import (released, verify, STAMP, TASKS, audit, five_log, summary, lanes,
                        indicators, check_slots, native)
from probe_stats import intervals
from pick_end_compare import draw_by_task

from clean_pair import classes
from clean_series import cell
import quiet_scale as prior

SEED = 139001
ORIGIN = '7278f56eafbc6d8ca375111cd40a1ab718e3bfbfbc0090688ea6f9e0c530dbc9'
FIVE,SIX = prior.FACTORS
FOUR,FORTYFIVE = FACTORS
ORDER = (KEY,FIVE,SIX,FOUR,FORTYFIVE)
PAIRS = {'four_five':(1,3), 'fortyfive_five':(1,4), 'four_fortyfive':(4,3)}


def estimate(success,slots,draws=5000):
    assert success.shape==(*slots.shape,5) and success.dtype==np.bool_
    assert slots.ndim==3 and slots.shape[:2]==(5,5)
    z=success.astype(np.int8)
    delta=np.stack([z[...,j]-z[...,i] for i,j in PAIRS.values()],axis=-1)
    assert np.array_equal(delta[...,2],delta[...,0]-delta[...,1])
    boot=draw_by_task(delta,slots,draws,SEED).mean(0)
    pts=dict(zip(PAIRS,delta.mean((0,1,2))*100.,strict=True))
    sims=dict(zip(PAIRS,boot.T,strict=True))
    return dict(seed=SEED,draws=draws,**intervals(pts,sims,tuple(PAIRS)))


def transitions(y):
    assert y.shape==(5,5,4096,5) and np.isin(y,range(4)).all()
    out={}
    for key,(i,j) in PAIRS.items():
        a,b=y[...,i],y[...,j]
        r=cell(a.ravel(),b.ravel())
        r['by_task']={name:cell(a[:,t].ravel(),b[:,t].ravel()) for t,name in enumerate(TASKS)}
        r['by_bank']=((b==0).sum((1,2))-(a==0).sum((1,2))).tolist()
        assert np.array_equal(np.sum([v['matrix'] for v in r['by_task'].values()],axis=0),r['matrix'])
        assert r['change'][0]==sum(r['by_bank'])==r['saved']-r['lost']
        out[key]=r
    return out


def main(root):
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
    y=np.empty((5,5,4096,5),dtype=np.int8)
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
            a=json.loads(f.read_bytes())
            trials=a['trials']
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
    d = dict(machine='original', at=113000, order=list(models), tasks=list(TASKS),
             trials=slots.size, slots=37530, manifest=STAMP, records=rows,
             totals=summary(rows,list(models)), evidence=source, scale={KEY:1.,**prior.FACTORS,**FACTORS})
    assert verify(d) == verify(ref) and d['totals'][KEY] == ref['totals'][KEY]
    panel = {k:indicators(*np.stack(v,axis=1)) for k,v in data.items()}
    for name,w in panel.items():
        for code,f in [('clean','by_task'),('safety','safety'),('timeout','timeout')]:
            assert w[code].sum((0,2)).tolist() == d['totals'][name][f]
    for k in previous['order']:
        assert previous['totals'][k]==d['totals'][k]
    ok=np.stack([v['clean'] for v in panel.values()],axis=-1)
    assert np.array_equal(ok,y==0)
    est=estimate(ok,slots)
    mode=transitions(y)
    for code,x in mode.items():
        assert abs(est['items'][code]['pp']*1024-x['change'][0])<1.e-8
    counts={name:[np.bincount(t.ravel(),minlength=4).tolist() for t in a.transpose(1,0,2)]
            for name,a in zip(ORDER,np.moveaxis(y,-1,0),strict=True)}
    return dict(**d,**est,detail=mode,classes=['success','force','other','timeout'],counts=counts,
                common_failures=int(np.count_nonzero((y[...,[1,3,4]]!=0).all(-1))))


if __name__ == '__main__':
    torch.set_num_threads(2)
    print(json.dumps(main(Path(sys.argv[1])),indent=2,allow_nan=False))
