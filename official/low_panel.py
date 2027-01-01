"""Same-policy paired success rates at fixed original engine and fixed five evaluation banks."""
from pathlib import Path
import sys, json
import numpy as np
import torch
from low_scale import (make, KEY, ORIGINAL, RECORD, CARDS, SEEDS, BANKS, HERE,
                         FACTORS, endpoint, metadata, digest)
from bend_panel import (released, verify, STAMP, TASKS, audit, five_log, summary, lanes,
                        indicators, check_slots, native)
from probe_stats import intervals
from pick_end_compare import draw_by_task

from clean_pair import classes
from clean_series import cell
import quiet_scale as prior
import fine_scale as mid

SEED = 139002
ORIGIN = 'da2ebcde89cb6db0adf3cbe0e0736e93106dc7aa00be97359489177c7ceae96c'
FIVE,SIX = prior.FACTORS
FOUR,FORTYFIVE = mid.FACTORS
THIRTY,THIRTYFIVE = FACTORS
ORDER = (KEY,SIX,FIVE,FORTYFIVE,FOUR,THIRTYFIVE,THIRTY)
RATES = (100,60,50,45,40,35,30)
PAIRS = {f'{RATES[j]}_{RATES[i]}': (i,j) for j in range(1,len(ORDER)) for i in range(j)}
assert len(PAIRS)==21


def estimate(success,slots,draws=5000):
    assert success.shape==(*slots.shape,7) and success.dtype==np.bool_
    assert slots.ndim==3 and slots.shape[:2]==(5,5)
    z=success.astype(np.int8)
    delta=np.stack([z[...,j]-z[...,i] for i,j in PAIRS.values()],axis=-1)
    assert np.array_equal(delta[...,2],delta[...,1]-delta[...,0])
    boot=draw_by_task(delta,slots,draws,SEED).mean(0)
    pts=dict(zip(PAIRS,delta.mean((0,1,2))*100.,strict=True))
    sims=dict(zip(PAIRS,boot.T,strict=True))
    return dict(seed=SEED,draws=draws,**intervals(pts,sims,tuple(PAIRS)))


def transitions(y):
    assert y.shape==(5,5,4096,7) and np.isin(y,range(4)).all()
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


def choose(fail):
    """Tie-break toward larger noise. Indices always into descending scale order."""
    assert fail.ndim==3 and fail.shape[0:2]==(5,5) and fail.shape[2]==len(ORDER)
    assert np.issubdtype(fail.dtype,np.integer) and fail.min()>=0
    by_task=np.argmin(fail.sum(0),axis=-1)
    best=np.argmin(fail.sum((0,1)))
    i=np.arange(5)
    folds=[]
    for j,x in enumerate(fail):
        train=np.delete(fail,j,axis=0).sum(0)
        one=int(np.argmin(train.sum(0)))
        separate=np.argmin(train,axis=1)
        folds.append(dict(bank=j, common=one, by_task=separate.tolist(),
                          common_fail=x[:,one].tolist(), task_fail=x[i,separate].tolist()))
    oracle=int(fail.sum(0)[i,by_task].sum())
    fixed=int(fail[:,:,best].sum())
    common=sum(sum(r['common_fail']) for r in folds)
    each=sum(sum(r['task_fail']) for r in folds)
    assert oracle<=fixed<=common and oracle<=each
    return dict(folds=folds,best=int(best),task=by_task.tolist(),fixed=fixed,oracle=oracle,
                held_common=common,held_task=each)


def select(y):
    assert y.shape==(5,5,4096,7) and np.isin(y,range(4)).all()
    fail=(y!=0).sum(2)
    d=choose(fail)
    n=np.stack([y[j,:,:,r['common']] for j,r in enumerate(d['folds'])])
    t=np.stack([np.stack([y[j,i,:,s] for i,s in enumerate(r['by_task'])])
                for j,r in enumerate(d['folds'])])
    assert n.shape==t.shape==y.shape[:-1]
    assert np.count_nonzero(t)==d['held_task'] and np.count_nonzero(n)==d['held_common']
    a=y[...,ORDER.index(FOUR)]
    d['paired']={k:cell(u.ravel(),v.ravel()) for k,u,v in [('common_40',a,n),('task_40',a,t),('task_common',n,t)]}
    d['common_failure']=int(np.all(y!=0,axis=3).sum())
    d['types']=[int(np.all(y==k,axis=3).sum()) for k in range(1,4)]
    d['by_task']=np.all(y!=0,axis=3).sum((0,2)).tolist()
    assert sum(d['types'])<=d['common_failure']==sum(d['by_task'])<=d['oracle']
    d['fail']=fail.tolist()
    return d


def main(root):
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
        old = prior if k in prior.FACTORS else mid if k in mid.FACTORS else None
        f=old.metadata(k) if old else metadata(k)
        rec=released(f)
        assert rec==(old.make(root,k) if old else make(root,k))
        src[k]=((old.endpoint if old else endpoint)(root,k),rec['sha'],digest(f))
        source[k]=digest(f)
        if old:
            assert digest(f)==previous['evidence'][k]
    assert tuple(src)==ORDER
    y=np.empty((5,5,4096,7),dtype=np.int8)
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
             totals=summary(rows,list(models)), evidence=source, scale={KEY:1.,**prior.FACTORS,**mid.FACTORS,**FACTORS})
    assert verify(d) == verify(ref) and d['totals'][KEY] == ref['totals'][KEY]
    panel = {k:indicators(*np.stack(v,axis=1)) for k,v in data.items()}
    for name,w in panel.items():
        for code,f in [('clean','by_task'),('safety','safety'),('timeout','timeout')]:
            assert w[code].sum((0,2)).tolist() == d['totals'][name][f]
    for k in previous['order']:
        assert previous['totals'][k]==d['totals'][k]
    ok=np.stack([v['clean'] for v in panel.values()],axis=-1)
    assert np.array_equal(ok,y==0)
    assert [d['scale'][k] for k in ORDER]==[v/100 for v in RATES]
    est=estimate(ok,slots)
    mode=transitions(y)
    for code,x in mode.items():
        assert abs(est['items'][code]['pp']*1024-x['change'][0])<1.e-8
    counts={name:[np.bincount(t.ravel(),minlength=4).tolist() for t in a.transpose(1,0,2)]
            for name,a in zip(ORDER,np.moveaxis(y,-1,0),strict=True)}
    return dict(**d,**est,detail=mode,classes=['success','force','other','timeout'],counts=counts,
                choices=select(y),origin=ORIGIN)


if __name__ == '__main__':
    torch.set_num_threads(2)
    print(json.dumps(main(Path(sys.argv[1])),indent=2,allow_nan=False))
