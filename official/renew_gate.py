"""Separate pathway occupancy from the number of withheld forks, using the recorded pre-action budget."""
import json
from pathlib import Path
import sys
import torch
import numpy as np
from renew_traffic import digest,load

GROUPS=('head','duration','price')
CAP=20


def audit(budget,selective,*,limit=CAP):
    assert limit in (5,10,20,40)
    assert budget.ndim==2 and budget.shape[1]==4 and budget.dtype.kind in 'iu'
    assert (budget>=0).all()
    active,fresh,wish,chosen=budget.astype(np.int64).T
    assert (active+fresh<=4096).all()
    pool=np.minimum(limit,active)
    available=np.minimum(pool,fresh//2)
    assert (wish<=pool).all()
    if not selective:
        assert np.array_equal(wish,pool)
    assert np.array_equal(chosen,np.minimum(wish,fresh//2))
    loss=available-chosen
    assert (loss>=0).all()
    summary=dict(checks=len(active),nominal=limit*len(active),limited_by_age_or_history=int((limit-pool).sum()),
                 limited_by_space=int((pool-available).sum()),unrestricted=int(available.sum()),
                 pre_space_vetoes=int((pool-wish).sum()),vetoes=int(loss.sum()),veto_active=int((loss>0).sum()),
                 chosen=int(chosen.sum()),at_capacity=int((chosen==limit).sum()),empty=int((chosen==0).sum()))
    assert summary['vetoes']<=summary['pre_space_vetoes']
    assert summary['nominal']==sum(summary[k] for k in ('limited_by_age_or_history','limited_by_space','vetoes','chosen'))
    return summary


def combine(data):
    return {k:sum(z[k] for z in data) for k in data[0]}


def run(folder,n,*,first=74,sprint_cap=None):
    assert sprint_cap in (None,5,10,20,40)
    assert first in (74,76)
    begin=72000 if first==74 else 76000
    assert n in (36,4000)
    output={}
    keys=(GROUPS if first==74 else ('price',)) if sprint_cap is None else ('price','sprint')
    for key in keys:
        rule='price' if key=='sprint' else key
        limit=sprint_cap if key=='sprint' else CAP
        stem='Renew'+key.capitalize()+f'S{first}U'+str(n)
        f=Path(stem+'.json')
        data=json.loads(f.read_bytes())
        assert data['stem']==stem and data['rule']==rule and data['limit']==limit
        assert data['age']==begin+n and data['entropy_off']==0
        assert data['updates']==n and data['entropy_on']==n and not data['solver_faults']
        detail=[]
        ranks=[]
        for seed,record in zip((first,first+1),data['ranks'],strict=True):
            path=folder/'target20'/'search'/stem/f'pool-{seed}.pt'
            assert digest(path)==record['tape'] and record['seed']==seed
            tape=load(path)
            budget=tape['budget'].numpy()
            meta=record['branches']
            x=audit(budget,rule=='price',limit=limit)
            assert x['checks']==(32*n-1)//8==meta['decisions']
            assert x['chosen']==meta['copies']==len(tape['moves'])
            assert x['empty']==meta['empty']
            assert np.array_equal(np.bincount(tape['moves'][:,0].long().numpy()//8,
                       minlength=len(budget)+1),np.r_[0,budget[:,3]])
            t=meta['second']
            assert t['steps']==t['steps_past_block']+t['same_block']
            x.update(steps=t['steps'],cross_steps=t['steps_past_block'],cross_copies=t['past_block'],
                     same_steps=t['same_block'],censored=t['censored'])
            ranks.append(x)
            tick=8*np.arange(1,len(budget)+1)
            detail.append([audit(budget[(tick>32000*j)&(tick<=32000*(j+1))],rule=='price',limit=limit)
                           for j in range((n+999)//1000)])
            del tape
        total=combine(ranks)
        by_window=[combine(v) for v in zip(*detail,strict=True)]
        assert all(total[k]==v for k,v in combine(by_window).items())
        output[key]=dict(inputs=digest(f),ranks=ranks,windows=by_window,total=total)
    return dict(updates=n,method='observed active set and reset capacity before ranking',groups=output)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))
