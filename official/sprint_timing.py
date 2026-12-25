"""Reread the frozen evaluation records. No new simulations and no fitting."""
import json,sys
from pathlib import Path
import torch
import numpy as np
from policy_probe import STD
from state_risk import digest,load
from sprint_panel import ARMS,AGES,label,origin,collect,pair,PRIOR,FULL


def partition(z):
    m=[z['by100'],z['clean']&~z['by100'],z['safety'],z['timeout']]
    a=np.stack(m)
    assert a.shape==(4,5,5,4096) and a.dtype==bool
    assert not (a[0]&~z['clean']).any() and (a.sum(0)==1).all()
    return a.argmax(0)


def margins(m):
    assert m.shape==(5,4,4) and (m>=0).all() and (m==np.floor(m)).all()
    assert (m.sum((1,2))==20480).all()
    x=m[:,0,1:]-m[:,1:,0]
    net=m.sum(2)-m.sum(1)
    assert (x.sum(1)==net[:,0]).all()
    assert (net.sum(1)==0).all()
    return dict(by100=x.tolist(),success=net[:,:2].sum(1).tolist(),
                early=m.sum(2)[:,0].tolist(),other=m.sum(1)[:,0].tolist())


def transitions(left,right,old):
    # Axes are task, left outcome, right outcome. The five banks share task order.
    p=partition(left)
    q=partition(right)
    t=np.stack([np.bincount((4*p[:,i]+q[:,i]).ravel(),minlength=16) for i in range(5)]).reshape(5,4,4)
    assert pair(left,right)==old
    row=margins(t)
    assert np.sum(row['by100'],1).tolist()==old['by100']['by_task']
    assert row['success']==old['clean']['by_task']
    return dict(matrix=t.tolist(),**row)


def read(root,a):
    assert a in AGES
    base=Path(f'sprintPoint{a}.json')
    d=json.loads(base.read_bytes())
    fresh,panel,_=collect(root,(a,))
    fresh['files']['sprintPrecision76.json']=PRIOR
    assert json.loads(json.dumps(fresh,allow_nan=False))=={k:v for k,v in d.items() if k!='pairs'}
    actions={}
    for m in ARMS:
        k=label(m,a)
        path,rec=origin(m,a).source(root,k)
        assert digest(path)==rec['sha']==d['totals'][k]['sha']
        sig=load(path)['actor_state_dict'][STD]
        assert sig.shape==(8,) and sig.isfinite().all() and (sig>0.).all()
        actions[m]=dict(model=rec['sha'],sigma=sig.tolist())
    table={}
    for l,r,_ in FULL:
        if l in ARMS:
            k=l+'_'+r
            table[k]=transitions(panel[l,a],panel[r,a],d['pairs'][k][str(a)])
    return dict(age=a,point=digest(base),data=actions,transitions=table)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(read(Path(sys.argv[1]),int(sys.argv[2])),indent=1,allow_nan=False))
