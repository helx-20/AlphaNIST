"""Set fixed scales from pre-action scores and reset counts in a historical stream."""
from pathlib import Path
import json
import sys

import numpy as np
from five import TASKS
from search_trial import START,SAFETY
from state_risk import load,digest
from rolling_rank import COLUMNS

RANK='a581567e4fd7c83bac7927c8317a9e1c2239793c1f550b20e92bd4accfa25818'
WARM=352
FAN=8
LEAVES=32
BREAKS=np.arange(1,FAN,dtype=np.float64)+.5


def scale(scores,budget):
    """First excluded threshold rounded up strictly to the next millionth."""
    assert scores.ndim==1 and np.isfinite(scores).all() and ((scores>=0)&(scores<=1)).all()
    assert 0<=budget<len(scores)*(FAN-1)
    priority=(scores[:,None]/BREAKS).ravel()
    i=len(priority)-1-budget
    edge=np.partition(priority,i)[i]
    q=int(np.floor(edge*1e6))+1
    return (q+int(q/1e6<=edge))/1e6


def accept(scores,room,c0):
    """CPU reference for a single task. Source order breaks a marginal tie."""
    assert c0>0 and room>=0 and scores.ndim==1
    priority=scores[:,None]/BREAKS
    demand=priority>=c0
    used=demand.copy()
    if int(demand.sum())>room:
        order=np.argsort(-priority.ravel(),kind='stable')
        used.ravel()[order[room:]]=False
    assert (used[:,1:]<=used[:,:-1]).all() and used.sum()==min(room,demand.sum())
    return demand.sum(1)+1,used.sum(1)+1


def estimate(task,age,score,scales=None):
    """No counterfactual dynamics: every source here still has path multiplier one."""
    assert task.shape==age.shape==score.shape and task.ndim==2
    assert ((task>=0)&(task<5)).all() and ((age>=0)&(age<350)).all()
    assert np.isfinite(score).all() and ((score>=0)&(score<=1)).all()
    result={}
    for t,name in enumerate(TASKS):
        fresh=((task==t)&(age==0)).sum(1)
        active=(task==t)&(age>0)
        capacity=int((fresh//2).sum())
        c=scale(score[active],capacity) if scales is None else scales[t]
        asked=np.zeros(FAN,np.int64)
        granted=asked.copy()
        limited=0
        for r,m in enumerate(fresh//2):
            raw,real=accept(score[r,active[r]],int(m),c)
            asked+=np.bincount(raw,minlength=FAN+1)[1:]
            granted+=np.bincount(real,minlength=FAN+1)[1:]
            limited+=int((raw!=real).any())
        assert asked.sum()==granted.sum()==active.sum()
        extra=np.arange(FAN)
        assert granted@extra<=capacity
        if scales is None:
            assert asked@extra<=capacity
        result[name]=dict(c0=round(float(c),7),resets=int(fresh.sum()),capacity=capacity,
                          active=int(active.sum()),requested=int(asked@extra),
                          issued=int(granted@extra),by_requested_fan=asked.tolist(),
                          by_issued_fan=granted.tolist(),limited_ticks=limited)
    total={k:sum(v[k] for v in result.values()) for k in ('resets','capacity','active','requested','issued')}
    assert total['active']+total['resets']==task.size
    return dict(ticks=len(task),lanes=task.shape[1],totals=total,by_task=result,
                scales=[v['c0'] for v in result.values()])


def calibrate(root):
    path=root/'balanced20/rank53/rank.pt'
    assert digest(path)==RANK
    data=load(path)
    cfg=data['cfg']
    assert cfg['sha']==START and cfg['score_sha']['equal']==SAFETY
    assert data['columns']==list(COLUMNS) and COLUMNS[-1]=='equal'
    assert cfg['horizon']==350 and cfg['factor']==0 and cfg['source_sampler']=='test_distribution'
    x=data['rows'].numpy()
    assert x.shape==(1312,2560,9)
    slots=x[:,:,1].astype(int)
    assert np.array_equal(data['tape'].numpy()[x[:,:,0].astype(int)],slots)
    assert np.array_equal(x[1:,:,2]==0,x[:-1,:,3]==1)
    task=data['cells'].numpy()[slots]%5
    table=estimate(task[WARM:],x[WARM:,:,2],x[WARM:,:,-1])
    return dict(source=RANK,policy=START,safety=SAFETY,warmup=WARM,
                max_fan=FAN,max_leaves=LEAVES,**table)


if __name__=='__main__':
    print(json.dumps(calibrate(Path(sys.argv[1])),allow_nan=False,indent=2))
