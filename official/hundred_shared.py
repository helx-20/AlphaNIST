"""Distinguish persistence on a single trial from persistence on every trial of one initial state."""
import sys,json
from pathlib import Path
import numpy as np
from hundred_phase import investigate,digest,ARMS,persist


def breakdown(y,slots):
    assert y.ndim==4 and y.shape[1:]==slots.shape and np.isin(y,np.arange(8)).all()
    out=persist(y)
    force=(y>=1)&(y<=5)
    masks=dict(first=(y==1).all(0),later=(force&(y!=1)).all(0),
               contact_time_changed=force.all(0)&(y==1).any(0)&(y!=1).any(0),
               outside=(y==6).all(0),timeout=(y==7).all(0))
    masks['mixed']=(y>0).all(0)&~np.stack(list(masks.values())).any(0)
    masks['all']=(y>0).all(0)
    assert np.array_equal(sum(v.astype(int) for k,v in masks.items() if k!='all'),masks['all'].astype(int))
    by={}
    for k,select in masks.items():
        n=s=one=never=hit=all_siblings=0
        for i in range(slots.shape[0]):
            for j in range(slots.shape[1]):
                loc=select[i,j]
                _,ids,size=np.unique(slots[i,j],return_inverse=True,return_counts=True)
                count=np.bincount(ids[loc],minlength=len(size))
                used=count>0
                wins=np.bincount(ids,weights=(y[:,i,j]==0).any(0),minlength=len(size))
                n+=int(count.sum())
                s+=int(used.sum())
                one+=int((used&(size==1)).sum())
                never+=int((used&(size>1)&(wins==0)).sum())
                hit+=int((used&(wins>0)).sum())
                all_siblings+=int((used&(size>1)&(count==size)).sum())
        assert s==one+never+hit and s<=n and all_siblings<=never
        by[k]=dict(trials=n,slots=s,singletons=one,all_failed_repeated=never,
                   some_success=hit,all_same_repeated=all_siblings,task_trials=select.sum((0,2)).tolist())
    assert by['all']['trials']==out['all_failed'] and by['first']['trials']==out['always_first']
    return dict(**out,detail=by)


def check(root,end):
    hold={}
    local=investigate(root,end,hold)
    f=Path(f'hundredPhase{end}.json')
    assert json.loads(f.read_bytes())==json.loads(json.dumps(local))
    inputs={f.name:digest(f)}
    data={}
    slots=hold['slots']
    for g,keys in [('scaled',['scaled']),('native',['native']),('both',['scaled','native'])]:
        for name,arms in [('MR',('MR',)),('all',ARMS)]:
            y=np.stack([row[m] for key in keys for row in hold[key].values() for m in arms])
            data[g+'_'+name]=dict(n=len(y),**breakdown(y,slots))
    return dict(end=end,inputs=inputs,analyses=data)


if __name__=='__main__':
    print(json.dumps(check(Path(sys.argv[1]),int(sys.argv[2])),allow_nan=False,indent=2))
