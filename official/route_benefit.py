"""Diagnose whether a fixed high initial score marks states helped by the new policy.
This reads the two confirmation tables only after the route lock has been verified.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from fixed_five import TASKS
from route_evidence import read
from route_pilot import contrast,counts
from route_selection import baseline,direct,lock,same
from route_tables import CONFIRM
from state_risk import digest


def common(runs,levels):
    assert set(runs)=={'old','new','start','step'} and set(levels)=={'start','step'}
    lanes=runs['old'][1]['lane']
    for pair in runs.values():
        same(runs['old'],pair)
        ids=pair[1]['lane']
        assert np.all(np.diff(ids)>0)
        lanes=np.intersect1d(lanes,ids,assume_unique=True)
    assert len(lanes)>0
    out={}
    for m,(_,x) in runs.items():
        ix=np.searchsorted(x['lane'],lanes)
        assert np.array_equal(x['lane'][ix],lanes)
        for key in ('start','slot','task'):
            field='score' if key=='start' else key
            base=out.setdefault(field,x[key][ix])
            assert np.array_equal(base,x[key][ix])
        out[m]=x['y'][ix]
        if m in levels:
            mask=x['start'][ix]>levels[m]
            assert np.array_equal(mask,x['trace']['initial_new'][ix])
            out[m+'_changed']=x['trace']['switches'][ix]>0
            if m=='start':
                assert not out[m+'_changed'].any()
                assert np.array_equal(x['trace']['new'][ix],mask*x['length'][ix])
    return out


def paired(a,b,mask,task):
    rec=contrast(a[mask],b[mask])
    gain=(b==0).astype(int)-(a==0).astype(int)
    adj=np.bincount(task[mask],weights=gain[mask],minlength=5).astype(int)
    by_task=np.bincount(task,minlength=5)
    assert by_task.min()>0
    assert adj.sum()==rec['net']==rec['gains']-rec['losses']
    return dict(**rec,by_task=adj.tolist(),pp=float(100*np.mean(adj/by_task)))


def summarize(panel,mode,level):
    assert mode in ('start','step') and 0<=level<1
    a,b,c=panel['old'],panel['new'],panel[mode]
    task=panel['task']
    first=panel['score']
    assert first.shape==a.shape==b.shape==c.shape==task.shape
    assert first.dtype==np.float32 and np.isfinite(first).all()
    assert first.min()>=0 and first.max()<=1 and task.min()==0 and task.max()==4
    high=first>level
    all_rows=np.ones_like(high)
    def group(keep):
        return dict(n=int(keep.sum()),by_task=np.bincount(task[keep],minlength=5).tolist(),
                    old=counts(a[keep]),new=counts(b[keep]),actual=counts(c[keep]),
                    changed=int(panel[mode+'_changed'][keep].sum()),
                    new_old=paired(a,b,keep,task),actual_old=paired(a,c,keep,task),
                    actual_new=paired(b,c,keep,task))
    data=dict(level=level,high=group(high),low=group(~high),whole=group(all_rows))
    for method in ('new_old','actual_old','actual_new'):
        for k in ('net','gains','losses','n','pp'):
            x,y,z=(data[f][method][k] for f in ('high','low','whole'))
            assert abs(x+y-z)<1.e-10
    if mode=='start':
        # A diagnostic combining the two native outcomes, never a substitute for a rerun.
        pred=np.where(high,b,a)
        delta=paired(pred,c,all_rows,task)
        data['splice']=dict(counts=counts(pred),actual_minus_splice=delta)
        for name,r,mask,sign in [('old',a,'high',1),('new',b,'low',-1)]:
            v=paired(r,pred,all_rows,task)
            for field in ('pp','net'):
                assert abs(v[field]-sign*data[mask]['new_old'][field])<1.e-10
                assert abs(v[field]+delta[field]-data['whole']['actual_'+name][field])<1.e-10
            data['splice']['vs_'+name]=v
    return data


def run(root,name):
    path=Path(f'routeLock64-{name}.json')
    proof=digest(path)
    decision=json.loads(path.read_bytes())
    assert decision==lock(root,name)
    levels={m:decision['interior'][m]['level'] for m in ('start','step')}
    blocks=[]
    records=[]
    for seed in CONFIRM:
        runs=dict(old=baseline(root,seed),new=direct(root,name,seed))
        for m,v in levels.items():
            runs[m]=read(root,name,m,v,seed)
        assert {k:r for k,(r,_) in runs.items()}==decision['reports'][str(seed)]
        panel=common(runs,levels)
        blocks.append(panel)
        records.append(dict(seed=seed,records={k:r['record'] for k,(r,_) in runs.items()},
                            common=len(panel['task']),excluded_union=20480-len(panel['task'])))
    all_data={k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    result={m:summarize(all_data,m,v) for m,v in levels.items()}
    for m in levels:
        if not sum(r['excluded_union'] for r in records):
            v=result[m]['whole']
            for k,f in [('old','old'),('new','new'),(m,'actual')]:
                assert v[f][0]==decision['confirm'][k]['success']
    assert proof==digest(path)
    return dict(name=name,proof=proof,records=records,tasks=list(TASKS),modes=result)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2]),allow_nan=False,indent=2))
