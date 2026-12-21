"""Secondary completion-time checks on the same long-run validation trials."""
import json
from pathlib import Path
import sys

import numpy as np

from failure_compare import durations
from five import TASKS
from light_curve import info
from matched import audit


def changes(a,b,u,v):
    """Compare all trials by deadline. Restrict duration shifts to common successes."""
    assert a.shape==b.shape==u.shape==v.shape and a.ndim==2 and len(a)==5
    assert np.isin(u,[0,1]).all() and np.isin(v,[0,1]).all()
    assert min(a.min(),b.min())>0 and max(a.max(),b.max())<=375
    def one(x,y,left,right):
        both=(left==1)&(right==1)
        dt=(y-x)[both]
        increase={}
        for t in (100,200,350,375):
            k=(left==1)&(x<=t)
            m=(right==1)&(y<=t)
            gained,lost=int((m&~k).sum()),int((k&~m).sum())
            increase[str(t)]=dict(gained=gained,lost=lost,pp=100.*(gained-lost)/k.size)
        return dict(through=increase,both=int(both.sum()),faster=int((dt<0).sum()),
                    slower=int((dt>0).sum()),unchanged=int((dt==0).sum()),
                    mean_actions=float(dt.mean()) if dt.size else None)
    return dict(all=one(a,b,u,v),tasks={name:one(x,y,left,right)
                for name,x,y,left,right in zip(TASKS,a,b,u,v,strict=True)})


def run(bank,curve):
    # Allow a partial set of checkpoints for integrity checks only.
    names=list(curve['models'])
    assert names[0]=='start' and len(set(names))==len(names)
    args=[(key,0) if key=='start' else (key.rstrip('0123456789'),curve['models'][key]['updates']//1000)
          for key in names]
    assert all(key==(arm+str(k) if k else 'start') for key,(arm,k) in zip(names,args,strict=True))
    keys,paths,metadata=zip(*(info(k,n) for k,n in args),strict=True)
    digest,stats,ys,slots=audit(bank,paths,keys)
    assert curve['bank']==digest and curve['n_trials']==slots.size==20480
    result={}
    lengths={}
    outcomes={}
    for name,key,y,meta in zip(names,keys,ys,metadata,strict=True):
        ref=curve['models'][name]
        assert key==ref['key'] and meta==ref['telemetry'] and stats[key]['sha']==meta['sha']
        trials=json.loads((bank/(key+'.json')).read_text())['trials']
        def shaped(k):
            return np.array([r[k] for r in trials]).reshape(8,5,512).transpose(1,0,2).reshape(5,-1)
        assert np.array_equal(shaped('slots'),slots)
        t=shaped('length')
        row=durations(t,y)
        assert row['all']['mean_actions']==ref['mean_success_actions']
        assert row['tasks']['rj45']['mean_actions']==ref['rj45_success_actions']
        assert row['all']['success']==ref['success']
        assert [z['success'] for z in row['tasks'].values()]==ref['by_task']
        result[name]=row
        outcomes[name],lengths[name]=y,t
    def pair(a,b,delta):
        r=changes(lengths[a],lengths[b],outcomes[a],outcomes[b])
        for name,v in [('all',r['all']),*r['tasks'].items()]:
            field='macro' if name=='all' else name
            assert abs(v['through']['375']['pp']-delta[field]['pp'])<1.e-10
            for part in ('gained','lost'):
                count=sum(delta[k][part] for k in TASKS) if name=='all' else delta[name][part]
                assert v['through']['375'][part]==count
        return r
    start={k:pair('start',k,curve['models'][k]['vs_start']) for k in names[1:]}
    pairs=[pair('control'+str(j),'tree'+str(j),v) for j,v in enumerate(curve['compared'],1)]
    return dict(bank=digest,models=result,vs_start=start,split_minus_control=pairs)


if __name__=='__main__':
    data=run(Path(sys.argv[1]),json.loads(Path(sys.argv[2]).read_text()))
    print(json.dumps(data,indent=2,allow_nan=False))
