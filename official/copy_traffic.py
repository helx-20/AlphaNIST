"""Separate additional physical copies from their original trajectories by task."""
from pathlib import Path
import json
import sys

import numpy as np

from five import TASKS
from score_report import segments,audit_starts,audit_events
from score_split import rule
from task_capacity import CAPS,room_by_task
from search_training import pair
from search_trial import Trial
from state_risk import digest,load


def physical(ends,discard,n,ticks):
    """Each lane starts at zero, then again immediately after each terminal step."""
    k,root,slot,path,done,failed,safety=ends.T
    order=np.argsort((k%n)*(ticks+1)+k//n)
    key=k[order]
    lo=key%n
    end=key//n+1
    start=np.where(lo!=np.roll(lo,1),0,np.roll(end,1))
    start[0]=0
    assert np.array_equal(lo[start==0],np.arange(n))
    assert np.array_equal(lo[end==ticks],np.arange(n))
    assert (end>start).all() and (end-start).sum()==n*ticks
    birth=start*n+lo
    # A copy may later land back on the same physical lane as its root.
    # Equality of lane numbers alone cannot identify a copy.
    clone=root[order]!=birth
    assert (root[order][clone]//n<start[clone]).all()
    assert np.array_equal(np.sort(birth[clone]),np.sort(discard[:,0]))
    return order,birth,clone,end-start


def rollout_mass(times,cap,cells,total,n,ticks):
    """Apply the normalization of each worker's 32-step rollout at every segment."""
    start,stop,root,slot,path=times
    task=cells[slot]%5
    fresh,_,taken=cap[root//n,task].T
    assert (fresh>taken).all()
    w=(fresh/(fresh-taken)).astype(np.float32)/path.astype(np.float32)
    sums=total.reshape(-1,32).sum(1,dtype=np.float64)
    assert (sums>0).all() and ticks==len(sums)*32
    prefix=np.r_[0.,np.repeat(32*n/sums,32).cumsum()]
    credit=w*(prefix[stop]-prefix[start])
    np.testing.assert_allclose(credit.sum(),n*ticks,rtol=1.e-9)
    return credit


def worker(record,side,method,n):
    ticks=record['ticks']
    cells=record['slots']['cells'].numpy()
    cap=side['capacity'].numpy()
    ends=side['ends'].numpy()
    dropped=side['discarded'].numpy()
    events=side['rows'][:,:-1].numpy().astype(np.int32)
    tail=side['tail'].numpy()
    initial,slots,_=audit_starts(record,cap,cells,ends,dropped,n,ticks,tail)
    info=audit_events(side,cells,cap,events,dropped,n,ticks)
    times=segments(initial,slots,events,dropped,ends,n,ticks)
    order,birth,clone,elapsed=physical(ends,dropped,n,ticks)
    key,root,slot,path,done,failed,safety=ends[order].T
    t=cells[slot]%5
    assert np.array_equal(np.sort(birth[~clone]),initial)
    assert np.array_equal(slot[~clone][np.argsort(birth[~clone])],slots)
    start,end,r,s,d=times
    lane=np.cumsum(start==0)-1
    j=np.searchsorted((birth%n)*(ticks+1)+birth//n,lane*(ticks+1)+start,side='right')-1
    assert (j>=0).all() and (lane==birth[j]%n).all()
    assert (start>=birth[j]//n).all() and (end<=key[j]//n+1).all()
    assert (s==slot[j]).all() and (r==root[j]).all()
    assert ((d>1)|~clone[j]).all()
    assert np.array_equal(np.bincount(j,weights=end-start),elapsed)
    mass=rollout_mass(times,cap,cells,side['mass'].numpy(),n,ticks)
    assert info['copies']==clone.sum()==cap[:,:,2].sum()
    active=done==0
    open_root=np.unique(root[active])
    open_slot=slots[np.searchsorted(initial,open_root)]
    result={}
    for task,name in enumerate(TASKS):
        offered,required,copies=cap[:,task,:].sum(axis=0)
        copied=clone&(t==task)
        live=t==task
        assert copied.sum()==copies and live.sum()==offered
        fresh=offered-copies
        assert fresh==(cells[slots]%5==task).sum()
        live_root=(cells[open_slot]%5==task).sum()
        limit=room_by_task(cap[1:,:,0],rule(method)[0])[:,task].sum()
        assert copies<=limit
        steps=elapsed[live].sum()
        copied_steps=elapsed[copied].sum()
        after=(d>1)&live[j]
        post=(end-start)[after].sum()
        assert steps==side['bucket'][:,task,0].sum().item()
        assert post==side['bucket'][0,task,0].item() and copied_steps<=post
        tail_slots=(cells[tail]%5==task).sum()
        result[name]=dict(reset_slots=offered,requested=required,capacity=limit,copies=copies,
            new_starts=fresh,final_unused=tail_slots,closed_roots=fresh-live_root,
            steps=steps,post_split_steps=post,copied_steps=copied_steps,
            copy_failures=failed[copied].sum(),failures=failed[live].sum(),
            loss_mass=mass[live[j]].sum(),copy_loss_mass=mass[copied[j]].sum())
    return result


def verified(base,trial):
    p=base/(trial.stem+'.json')
    data=json.loads(p.read_text())
    assert data['stem']==trial.stem and data['solver_faults']==0
    assert data['log']==digest(base/(trial.stem+'.log'))
    return data


def run(root,method,first):
    assert method in ('score','quarter','mass','thin',*CAPS)
    t=Trial(method,first,1000)
    a,b=(verified(Path('.'),x) for x in (t.control,t))
    pair(a,b)
    parts=[]
    for rank,worker_info in enumerate(b['ranks']):
        folder=t.folder(root/'target20')
        f=folder/f'tree-{t.seeds[rank]}.pt'
        g=folder/f'tree-1000-{rank}.pt'
        assert digest(f)==worker_info['record'] and digest(g)==worker_info['split']
        record,side=load(f),load(g)
        assert record['ticks']==side['ticks']==32000 and side['rank']==rank
        assert side.get('method','score')==method and record['seed']==t.seeds[rank]
        parts.append(worker(record,side,method,4096))
        del record,side
    result={}
    for task,name in enumerate(TASKS):
        x,y=(r[name] for r in parts)
        both={k:(float if k.endswith('mass') else int)(x[k]+y[k]) for k in x}
        ctr=np.array(a['bucket'])[:,task,:].sum(0)
        ref=np.array(b['bucket'])[:,task,:].sum(0)
        assert ref[0]==both['steps'] and ref[2]==both['failures']
        assert both['closed_roots']<=both['new_starts']<=both['reset_slots']
        # A closed root has no descendants in flight at the end of collection.
        # With ordinary PPO, each completion closes one independent episode start.
        both.update(ordinary_steps=int(ctr[0]),ordinary_closed_roots=int(ctr[1]),
                    ordinary_failures=int(ctr[2]),closed_gap=int(both['closed_roots']-ctr[1]))
        result[name]=both
    assert sum(r['steps'] for r in result.values())==262144000
    assert sum(r['copies'] for r in result.values())==sum(r['forks']['copies'] for r in b['ranks'])
    np.testing.assert_allclose(sum(r['loss_mass'] for r in result.values()),262144000,rtol=1.e-9)
    return dict(control=a['model']['sha'],candidate=b['model']['sha'],
                reports=[digest(Path(r['stem']+'.json')) for r in (a,b)],
                method=method,first=first,tasks=result)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3])),indent=2,allow_nan=False))
