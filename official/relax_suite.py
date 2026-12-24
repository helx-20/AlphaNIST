"""Pair the two deliberately biased cooldowns with their own archived C arms."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

from finish_state import TRAIN as STANDARD
from finish_suite import binding as baseline
from five_banks import BANKS
from fixed_five import verify
from grow_suite import matched
from grow_transfer import lookup
from long_panel import indicators
from relax_lock import ORIGINS,TRIALS,source,spec,reference,STEPS
from relax_verify import TRAIN
from score_bands import sample
from state_risk import digest

ORDER=tuple(k+'65' for m in TRIALS for k in (reference(m),m))
OUTCOMES=('clean','safety','timeout')


def binding(root,name):
    from relaxed_release import inspect,location
    from relaxed_state import doc
    key=name[:-2]
    assert key in TRIALS and name==key+'65'
    path,r=inspect(location(root,key),key)
    entry=doc()[0][key]
    assert r['age']==65000 and r['source']==source(key)
    assert r['table']==entry['table'] and r['classifier']==entry['model']
    assert spec(key,STEPS)==(r['stem'],r['arm']) and r['method']==key
    assert path.name=='model_65000.pt' and r['loss_rule']=='sqrt-split'
    return path,r


def job(root,host,name,seed):
    assert host=='original' and name in ORDER[1::2] and seed in BANKS
    folder=root/'fiveBanks'/str(seed)
    assert digest(folder/'bank.pt')==BANKS[seed]
    assert not any((folder/(name+t)).exists() for t in ('.json','-summary.json'))
    path,m=binding(root,name)
    return folder,path,m['sha'],m['log'],BANKS[seed]


def check_pair(c,d):
    assert d['method'] in TRIALS and c['method']==reference(d['method'])
    assert c['code']==STANDARD and d['code']==TRAIN and d['loss_rule']=='sqrt-split'
    assert 'loss_rule' not in c and c['arm']==d['arm']=='tree'
    assert c['age']==d['age']==65000 and d['source']==source(d['method'])
    for k in ('start','source','classifier','risk','anchors','table','ratio','first','initial'):
        assert c[k]==d[k],k
    for k in ('sha','log','audit','pilot'):
        assert c[k]!=d[k],k


def effects(panel,slots,reps=5000):
    assert set(panel)==set(ORDER) and slots.ndim==3 and slots.shape[:2]==(5,5)
    counts={}
    raw=[]
    for m in ORDER:
        y,t=panel[m]
        assert y.shape==t.shape==slots.shape
        r=indicators(y,t)
        counts[m]={k:int(v.sum()) for k,v in r.items()}
        raw.append(np.stack([r[k] for k in OUTCOMES],-1).astype(np.int8))
    data=np.stack(raw,-2).reshape(*slots.shape,2,2,3)
    diff=(data[...,1,:]-data[...,0,:])*np.array([1,-1,-1],np.int8)
    assert np.array_equal(diff[...,0],diff[...,1]+diff[...,2])
    # One draw per table/task/slot, shared by both origins, all tasks and all outcomes.
    design=diff[...,None]*np.eye(5,dtype=np.int8)[None,:,None,None,None,:]
    by_task=500*sample(design.reshape(*slots.shape,-1),slots,reps).reshape(reps,2,3,5)
    boot=np.concatenate([by_task,by_task.mean(1,keepdims=True)],1)
    assert np.allclose(boot[:,:,0],boot[:,:,1]+boot[:,:,2],rtol=0,atol=1.e-10)
    deltas=np.concatenate([diff,diff.mean(3,keepdims=True)],3)
    def interval(x):
        return np.quantile(x,[.025,.975],axis=0).tolist()
    result={}
    for i,origin in enumerate((*ORIGINS,'mean')):
        row={}
        for j,key in enumerate(OUTCOMES):
            v=deltas[...,i,j]
            draws=boot[:,i,j]
            net=float(v.sum())
            task=v.sum((0,2))
            z=dict(net=net,pp=float(100*v.mean()),interval=interval(draws.mean(1)),
                   by_bank=v.sum((1,2)).tolist(),by_task=task.tolist(),
                   task_intervals=interval(draws),other_four_pp=float(100*v[:,1:].mean()),
                   other_four_interval=interval(draws[:,1:].mean(1)))
            assert sum(z['by_task'])==sum(z['by_bank'])==net
            if i<2:
                c,d=ORDER[2*i:2*i+2]
                assert net==(counts[d][key]-counts[c][key])*(1 if not j else -1)
                z['net']=int(net)
                if not j:
                    z.update(wins=int((v==1).sum()),losses=int((v==-1).sum()))
                    assert z['wins']-z['losses']==net
            row[key]=z
        result[origin]=row
    return dict(counts=counts,contrasts=result,bootstrap=reps)


def run(root):
    path=Path('finish65.json')
    prev=json.loads(path.read_bytes())
    proofs={}
    for key,origin in zip(TRIALS,ORIGINS,strict=True):
        c,d=reference(key)+'65',key+'65'
        proofs[c]=baseline(root,c)
        proofs[d]=binding(root,d)
        check_pair(proofs[c][1],proofs[d][1])
        _,parent=lookup(root,origin,64000)
        assert parent['log']==prev['parents'][origin]
        assert parent['model']['sha']==proofs[d][1]['start']
        assert parent['changes'][-1]['network']==proofs[d][1]['classifier']
        assert parent['changes'][-1]['sha']==proofs[d][1]['risk']
    assert tuple(proofs)==ORDER and len({r['sha'] for _,r in proofs.values()})==4
    report,panel,slots=matched(root,proofs,65000)
    assert verify(report)==verify(prev)
    stats=effects(panel,slots)
    for k in ORDER:
        assert stats['counts'][k]['clean']==report['totals'][k]['success']
    for k in ORDER[::2]:
        for fld in ('training','totals'):
            assert report[fld][k]==prev[fld][k]
        assert stats['counts'][k]==prev['counts'][k]
        for a,b in zip(report['records'],prev['records'],strict=True):
            for fld in ('logs','models'):
                assert a[fld][k]==b[fld][k]
    return dict(**report,**stats,prior=digest(path))


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    if len(sys.argv)==5:
        print(*job(root,sys.argv[2],sys.argv[3],int(sys.argv[4])))
    else:
        assert len(sys.argv)==2
        print(json.dumps(run(root),indent=2,allow_nan=False))
