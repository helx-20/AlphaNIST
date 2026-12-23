"""Replay routing decisions, independently check bank order and charge only first episodes."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from five_banks import EVAL,OFFICIAL
from five_report import summarize
from fixed_five import TASKS
from route_run import PARTITION,directory
from route_tables import VALID,DEV,TEST,RATES,table,classifier,policies
from search_scoring import expected
from state_risk import load,digest


def switches(score,pick,length,mode,level):
    assert mode in ('step','start') and np.isfinite(level) and -1<=level<=1
    assert length.ndim==1 and length.dtype.kind in 'iu' and length.min()>0 and length.max()<=375
    assert score.shape==pick.shape==(int(length.sum()),)
    assert score.dtype==np.float32 and pick.dtype==np.bool_
    assert np.isfinite(score).all() and 0<=score.min()<=score.max()<=1
    offsets=np.r_[0,length.cumsum()[:-1]]
    initial=score[offsets]
    use=score if mode=='step' else np.repeat(initial,length)
    assert np.array_equal(pick,use>level)
    changes=np.r_[False,pick[1:]!=pick[:-1]]
    changes[offsets]=False
    to_old=changes&~pick
    to_new=changes&pick
    first=lambda v:np.minimum.reduceat(np.where(v,np.arange(len(v)),len(v)),offsets)
    def first_step(mask):
        ix=first(mask)
        return np.where(ix==len(mask),0,ix-offsets+1)
    def count(mask):
        return np.add.reduceat(mask.astype(np.int32),offsets)
    before=pick[offsets]
    after=pick[offsets+length-1]
    assert np.array_equal(before.astype(int)+count(to_new)-count(to_old),after.astype(int))
    return initial,dict(actions=length,new=count(pick),switches=count(changes),
                        to_old=count(to_old),to_new=count(to_new),first_old_return=first_step(to_old),
                        first_new=first_step(pick),initial_new=before.astype(int))


def totals(trace):
    def stats(v):
        a=v[v>0]
        return dict(episodes=len(a),median=float(np.median(a)) if len(a) else None)
    n=trace['new']
    t=trace['actions']
    assert ((n>=0)&(n<=t)).all()
    return dict(episodes=len(t),actions=int(t.sum()),new=int(n.sum()),fraction=float(n.sum()/t.sum()),
                new_at_start=int(trace['initial_new'].sum()),never_new=int((n==0).sum()),
                always_new=int((n==t).sum()),switches=int(trace['switches'].sum()),
                to_old=int(trace['to_old'].sum()),to_new=int(trace['to_new'].sum()),
                changed=int((trace['switches']>0).sum()),multiple=int((trace['switches']>=2).sum()),
                first_new=stats(trace['first_new']),first_return=stats(trace['first_old_return']))


def read(root,name,mode,level,seed,full=False):
    assert digest(Path('routeTables64.json'))==PARTITION
    folder=directory(root,name,mode,level,seed)
    raw=folder/'trials.json'
    data=json.loads(raw.read_bytes())
    spec=data['routing']
    _,_,proof=policies(root,name)
    assert all(spec[k]==v for k,v in proof.items()) and proof['old']==OFFICIAL
    assert (spec['mode'],spec['level'],spec['seed'])==(mode,level,seed)
    assert spec['source']==EVAL and spec['split']==PARTITION and spec['risk']==digest(classifier(root))
    assert spec['policy']==digest(Path(__file__).with_name('route_policy.py'))
    assert spec['runtime']==digest(Path(__file__).with_name('route_run.py'))
    assert spec['kind']==('validation' if seed in VALID else 'test')
    assert spec['bank']==data['bank']==digest(table(root,seed))
    assert data['quick_per_task']==4096 and data['horizon_steps']==375
    bank=load(table(root,seed))
    assert data['info']==bank['info'] and list(TASKS)==data['info']['tasks']
    summary=summarize(data)
    assert len(data['trials'])==8
    rows=[]
    scores=[]
    firsts=[]
    tapes=[]
    for i,r in enumerate(data['trials']):
        assert r['sha']==OFFICIAL and r['model']=='model_54000.pt' and r['factor']==.9
        assert r['seed']==seed+i and len(bytes.fromhex(r['initial']))==32
        ids=expected(bank['cells'].long(),seed+i)
        lane=np.asarray(r['lane'])
        assert len(lane)+r['excluded']==2560 and lane[0]>=0 and lane[-1]<2560 and np.all(np.diff(lane)>0)
        slots=np.asarray(ids)[lane]
        assert slots.tolist()==r['slots'] and (bank['cells'][slots]//5).tolist()==r['tag']
        assert r['task']==[r['names'].index(TASKS[j//512]) for j in lane]
        length=np.asarray(r['length'])
        flags=np.asarray(r['outcome'])
        assert flags.shape==(len(lane),5) and np.isin(flags,[0,1]).all() and flags.any(1).all()
        risk=flags[:,:3].any(1)
        y=np.where(risk,1,np.where(flags[:,3],0,2))
        assert np.all((flags[y==2,4]==1)&(length[y==2]==375))
        f=folder/f'gate-{seed+i}.pt'
        t=load(f)
        score=t['score'].numpy()
        pick=t['new'].numpy()
        assert r['gate']==dict(sha=digest(f),actions=int(length.sum()),new=int(pick.sum()),verified=[0,1,80,374])
        start,tape=switches(score,pick,length,mode,level)
        if full:
            scores.append(score)
        firsts.append(start)
        tapes.append(tape)
        rows.append(np.stack((2560*i+lane,slots,length,y)))
    lane,slot,length,y=np.concatenate(rows,axis=1)
    task=lane%2560//512
    trace={k:np.concatenate([v[k] for v in tapes]) for k in tapes[0]}
    assert np.array_equal(trace['actions'],length)
    counts=np.array([[int(((task==i)&(y==j)).sum()) for j in range(3)] for i in range(5)])
    assert counts[:,0].tolist()==[summary['tasks'][t]['success'] for t in TASKS]
    assert counts[:,2].tolist()==[summary['tasks'][t]['timeout_only'] for t in TASKS]
    assert abs(summary['macro']-np.mean(counts[:,0]/counts.sum(1)))<1.e-12
    stats=dict(spec=spec,record=digest(raw),valid=len(y),excluded=20480-len(y),
               success=int(counts[:,0].sum()),macro=summary['macro'],by_task=counts.tolist(),
               initial=[r['initial'] for r in data['trials']],routing=totals(trace),
               per_task=[totals({k:v[task==i] for k,v in trace.items()}) for i in range(5)])
    return stats,dict(lane=lane,slot=slot,length=length,y=y,task=task,start=np.concatenate(firsts),
                      all=np.concatenate(scores) if full else None,trace=trace)


def grid(root):
    results=[]
    scores=[]
    for seed in DEV:
        out,d=read(root,'poolplain55','step',1.,seed,True)
        assert out['routing']['new']==0
        results.append(out)
        scores.append(d['all'])
    x=np.concatenate(scores)
    levels=np.quantile(x,1.-np.array(RATES),method='higher')
    assert 0<=min(levels)<max(levels)<1 and np.all(np.diff(levels)<0)
    return dict(tables=PARTITION,validation=list(DEV),old=OFFICIAL,observations=len(x),rates=list(RATES),
                levels=levels.tolist(),realized=[float((x>k).mean()) for k in levels],results=results)


if __name__=='__main__':
    root=Path(sys.argv[1])
    torch.set_num_threads(2)
    if len(sys.argv)==2:
        print(json.dumps(grid(root),indent=2,allow_nan=False))
    else:
        assert len(sys.argv)==6
        name,mode,level,seed=sys.argv[2:]
        r,_=read(root,name,mode,float(level),int(seed))
        print('GATE_VERIFIED',name,mode,level,seed,r['success'],r['excluded'],r['routing']['new'],r['record'])
