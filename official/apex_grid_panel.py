"""Paired force, timeout and success changes under four fixed inference multipliers."""
from itertools import combinations
import json,sys
from pathlib import Path
import numpy as np
import torch
import apex_grid as spec
from apex_grid import SEEDS,BANKS,digest,SIX,NATIVE,previous
from apex_panel import classify,ENDS
from force_panel import detail,counts
from probe_stats import intervals
from seven_stats import draw_by_task
from fixed_five import verify,TASKS,STAMP
from five_development import audit,five_log,summary
from global_suite import lanes
from long_panel import indicators
from replica_metric import check_slots

SEED=979246
KEYS=('j797four92','j797five92',SIX,'j797raw92')
RATES=(.4,.5,.6,1.)
LABELS=('40','50','60','100')
PAIRS=tuple(combinations(range(4),2))
SHORT=('success','force','other_safety','timeout')
GROUPS=np.array([0,1,1,1,2,3])
assert set(KEYS)=={*spec.CELLS,SIX}


def choose(scores):
    """Withhold a complete bank. Prefer larger scale if the training banks tie."""
    assert scores.shape==(5,4) and scores.dtype.kind in 'iu' and scores.min()>=0
    fit=scores.sum(axis=0)-scores
    picks=3-np.argmax(fit[:,::-1],axis=1)
    assert (fit[np.arange(5),picks]==fit.max(1)).all()
    held=scores[np.arange(5),picks]
    return dict(indices=picks.tolist(),multipliers=[RATES[i] for i in picks],
                by_bank=held.tolist(),success=int(held.sum()))


def changes(small,large):
    assert large.shape==small.shape and small.shape[:2]==(5,5)
    z=np.stack([np.bincount((4*u+v).ravel(),minlength=16).reshape(4,4)
                for u,v in zip(large,small,strict=True)])
    for i in range(4):
        np.testing.assert_array_equal(z.sum(1)[:,i],(small==i).sum((1,2)))
        np.testing.assert_array_equal(z.sum(2)[:,i],(large==i).sum((1,2)))
    return dict(banks=z.tolist(),all=z.sum(0).tolist())


def analyze(y,slots,reps=5000):
    assert y.shape==(*slots.shape,4) and y.dtype.kind in 'iu'
    assert np.isin(y,np.arange(6)).all() and slots.shape[:2]==(5,5)
    groups=GROUPS[y]
    dif={}
    trans={}
    for i,j in PAIRS:
        key=LABELS[i]+'_'+LABELS[j]
        small,large=groups[...,i],groups[...,j]
        trans[key]=changes(small,large)
        for k in (0,1,3):
            dif[key+'_'+SHORT[k]]=(small==k).astype(np.int8)-(large==k)
    matrix=np.stack(list(dif.values()),-1)
    assert len(dif)==18
    v={k:float(z.mean()*100) for k,z in dif.items()}
    boot=dict(zip(dif,draw_by_task(matrix,slots,reps,SEED).mean(0).T,strict=True))
    table=intervals(v,boot,tuple(v))
    success=(y==0).sum((1,2))
    return dict(table=table,draws=reps,seed=SEED,counts={k:counts(y[...,j]).tolist() for j,k in enumerate(LABELS)},
                classes=ENDS,order=SHORT,transfers=trans,held=choose(success),by_bank=success.tolist())


def build(root):
    files={}
    def get(f):
        p=Path(f)
        files[p.name]=digest(p)
        assert files[p.name]==digest(spec.HERE/p.name)
        return json.loads(p.read_bytes())
    raw=get('sevenPoint92.json')
    past=get('apexScaleCheck97.json')
    verify(raw)
    verify(past)
    assert raw['at']==past['at']==92000
    paths={}
    for k,factor in zip(KEYS,RATES,strict=True):
        lib=previous if k==SIX else spec
        m=lib.CELLS[k]
        meta=lib.metadata(k)
        d=get(meta)
        assert d==lib.make(root,m,False)
        z=d['models'][k]
        assert d['train']==raw['training'][NATIVE]
        assert z['name']==NATIVE and z['source']==raw['totals'][NATIVE]['sha']
        assert d['n']==9600 and z['gpu']==[1]*5 and z['multiplier']==factor
        assert d['probe'][k]['native']['mean']==d['probe'][k]['changed']['mean']
        paths[k]=(lib.endpoint(root,k),z['sha'],files[meta.name])
    path,item=spec.original.source(root,NATIVE)
    assert item==raw['training'][NATIVE]
    assert digest(path)==item['sha']==paths[KEYS[3]][1]
    paths[NATIVE]=(path,item['sha'],item['log'])
    assert len({paths[k][1] for k in KEYS})==4 and paths[SIX][1]==past['totals'][SIX]['sha']
    return raw,past,paths,files


def inspect(root):
    raw,past,paths,files=build(root)
    slot=[]
    records=[]
    terminal=[]
    for i,(s,h) in enumerate(BANKS.items()):
        folder=root/'fiveBanks'/str(s)
        assert s==SEEDS[i] and digest(folder/'bank.pt')==h
        stems={k:spec.evaluation(k,s) for k in KEYS}
        rec,ok,index=audit(folder,s,{k:(n,paths[n][0]) for k,n in stems.items()})
        assert all(rec[k]==raw['records'][i][k]==past['records'][i][k]
                   for k in ('seed','bank','initial','slots'))
        logs={}
        group=[]
        for k,n in stems.items():
            p,sha,sig=paths[n]
            row=rec['models'][k]
            assert row['sha']==sha
            logs[k]=five_log('original',n,s,row,p,sig,folder)
            assert logs[k]['gpu']==1
            if n in (SIX,NATIVE):
                before=(past if n==SIX else raw)['records'][i]
                assert row==before['models'][n] and logs[k]==before['logs'][n]
            path=folder/(n+'.json')
            coarse=lanes(path,row,ok[k])
            kind=classify(detail(path,row,coarse)[0],coarse[1])
            mask=indicators(*coarse)
            for state,name in ((kind==0,'clean'),((kind>0)&(kind<5),'safety'),(kind==5,'timeout')):
                np.testing.assert_array_equal(state,mask[name])
            group.append(kind)
        records.append(dict(**rec,logs=logs,files=stems))
        slot.append(index)
        terminal.append(np.stack(group,-1))
    slots=np.stack(slot)
    check_slots(slots)
    d=dict(order=KEYS,rates=RATES,files=files,at=92000,slots=37530,trials=102400,tasks=list(TASKS),
           records=records,manifest=STAMP,totals=summary(records,KEYS))
    verify(d)
    assert d['totals'][SIX]==past['totals'][SIX]
    result=analyze(np.stack(terminal),slots)
    for k,label in zip(KEYS,LABELS,strict=True):
        q=np.asarray(result['counts'][label])
        for v,f in ((q[0],'by_task'),(q[1:5].sum(0),'safety'),(q[5],'timeout')):
            assert v.tolist()==d['totals'][k][f]
    d['diagnostic']=result
    return d


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(inspect(Path(sys.argv[1])),indent=2,allow_nan=False))
