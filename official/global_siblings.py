"""Count complete split roots by whether none, some or all descendant mass failed."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from fixed_five import TASKS
from global_cohorts import SEEDS,SIZE,WIDTH,inspect
from global_reweight import weights
from light_split import FIELDS
from pool_evidence import inputs
from state_risk import digest,load

SPLIT=('pooltree','flowtree','histtree','histlight')


def groups(root,slot,twelfths,safety):
    # Once a path has branched it can never be discarded. A later split
    # replaces a child of weight 1/2 by two children of weight 1/4.
    assert root.shape==slot.shape==twelfths.shape==safety.shape and root.ndim==1
    assert np.isin(twelfths,[3,6]).all() and np.isin(safety,[0,1]).all()
    ids,first,inv,cnt=np.unique(root,return_index=True,return_inverse=True,return_counts=True)
    assert np.array_equal(slot[first][inv],slot) and (cnt<=4).all()
    mass=np.bincount(inv,weights=twelfths).astype(np.int64)
    assert np.isin(mass,[3,6,9,12]).all()
    secure=np.bincount(inv,weights=safety).astype(np.int64)
    return ids,slot[first],mass//3,cnt,secure


def included(large,small):
    # Compare multisets. Concurrent repeats of one slot are distinct resets.
    if not len(small):
        return
    values,n=np.unique(small,return_counts=True)
    ordered=np.sort(large)
    assert (np.searchsorted(ordered,values,'right')-np.searchsorted(ordered,values)>=n).all()


def rank_counts(task,row,draw,tape,p,q,ticks):
    raw=tape['rows'].numpy()
    assert tape['fields']==list(FIELDS) and raw.shape[1]==8
    nums=raw[:,[0,1,2,3,4,5,7]]
    tick,k,age,slots,fan,prior,extra=nums.astype(np.int64).T
    assert np.array_equal(nums,nums.astype(np.int64))
    assert (tick>0).all() and (tick<ticks).all() and (tick%8==0).all()
    assert (age>0).all() and (age<350).all() and (age<=tick).all()
    assert (slots>=0).all() and (slots<SIZE).all() and np.array_equal(task[slots],k)
    assert np.isin(prior,[6,12]).all() and np.isin(fan,[2,4]).all()
    assert (fan==extra+1).all() and (prior[fan==4]==12).all()
    last=ticks-350
    birth=tick-age
    # Unsplit paths only can be members of the low group. Prior 12 marks
    # the unique first fork of a reset, while 6 is downstream of a fork.
    first=(prior==12)&(birth<=last)
    forks=birth[first]*SIZE+slots[first]
    first_two=(prior==12)&(birth<=last)&(fan==2)
    later=(prior==6)&(birth<=last)
    included(np.repeat(birth[first_two]*SIZE+slots[first_two],2),birth[later]*SIZE+slots[later])
    # Check every new fork is compatible with an actual reset, respecting ties.
    at=row['when']
    keep=np.searchsorted(at,last,'right')
    ix=row['slots']
    assert at[-1]<=ticks
    values,count=np.unique(forks,return_counts=True)
    lo=np.searchsorted(at,values//SIZE)
    hi=np.searchsorted(at,values//SIZE,'right')
    assert (lo<hi).all()
    # Look up the recorded (birth,slot) pairs in blocks to avoid sorting the whole tape.
    for begin in range(0,len(values),100000):
        end=min(len(values),begin+100000)
        left,right=lo[begin],hi[end-1]
        assert right<=keep
        included(at[left:right]*SIZE+ix[left:right],np.repeat(values[begin:end],count[begin:end]))
    edges=draw.get('after',[])
    tables=draw['versions'].numpy() if 'versions' in draw else q[None]
    use=row['birth']<=last
    root=row['where'][use]
    fs=row['slot'][use]
    assert np.array_equal(at[root],row['birth'][use])
    assert (row['terminal'][use]<ticks).all()
    base=weights(at[root],fs,p,tables,edges).astype(np.float32)
    units=np.array([3,6,12,16])
    test=base[:,None]*(units/12).astype(np.float32)[None,:]==row['weight'][use,None]
    assert (test.sum(1)==1).all()
    uw=units[test.argmax(1)]
    forked=uw<12
    unsplit=root[~forked]
    assert len(np.unique(unsplit))==len(unsplit)
    roots,failed,quart,paths,secure=groups(root[forked],fs[forked],uw[forked],row['safety'][use][forked])
    assert not np.intersect1d(roots,unsplit).size
    included(forks,at[roots]*SIZE+failed)
    def freq(g,v=None):
        return np.bincount(g,weights=v,minlength=5).astype(np.int64)
    t=task[failed]
    failed_mass=np.stack([freq(t[quart==i]) for i in range(1,5)])
    total=freq(k[first])
    success=total-failed_mass.sum(0)
    assert (success>=0).all()
    assert (freq(k[first])+freq(k[later])==freq(k[birth<=last])).all()
    both=(secure>0)&(secure<paths)
    return dict(total=total,first_two=freq(k[first_two]),repeated=freq(k[later]),
                success=success,mixed=failed_mass[:3].sum(0),all_failed=failed_mass[3],
                failed_mass=failed_mass,failed_paths=freq(t,paths),two_failure_types=freq(t[both]),
                roots_unsplit=freq(task[ix[unsplit]]),extra=freq(k[birth<=last],extra[birth<=last]))


def run(folder,m,n):
    assert m in SPLIT and n in (36,5000)
    tag=f'Search{m.capitalize()}S66U{n}'
    a=folder/f'{tag}.json'
    b=folder/f'cohort63{n}{m}.json'
    values=json.loads(a.read_bytes())
    proof=json.loads(b.read_bytes())
    assert proof['source']==digest(a) and proof['method']==m and proof['tasks']==list(TASKS)
    assert values['log']==digest(folder/f'{tag}.log') and values['updates']==n
    assert values['arm']=='tree' and not values['solver_faults']
    tasks,_,p,q=inputs(folder)
    data=[]
    for i,(seed,v) in enumerate(zip(SEEDS,values['ranks'],strict=True)):
        path=folder/'target20'/'search'/tag
        rec=path/f'tree-{n}-{i}.pt'
        assert digest(rec)==v['tree']
        tape=load(rec)
        assert tape['rank']==i and tape['ticks']==n*32 and tape['period']==8
        assert len(tape['rows'])==v['branches']['events']
        row=inspect(folder,tag,'tree',seed,v,p,q,n*32,False)
        d=load(path/f'tree-{seed}.pt')['draw_summary']
        data.append(rank_counts(tasks,row,d,tape,p,q,n*32))
    z={k:data[0][k]+data[1][k] for k in data[0]}
    complete=proof['resolved']
    assert (z['success']+z['mixed']+z['all_failed']==z['total']).all()
    assert (z['extra']==3*z['total']-2*z['first_two']+z['repeated']).all()
    assert np.array_equal(z['roots_unsplit']+z['mixed']+z['all_failed'],complete['by_root'])
    assert np.array_equal(z['roots_unsplit']+z['failed_paths'],complete['by_path'])
    assert sum(z['failed_paths']-z['mixed']-z['all_failed'])==complete['extra']
    return dict(method=m,updates=n,source=digest(a),cohort=digest(b),tasks=list(TASKS),
                complete_starts=complete['starts'],last_birth=complete['last_birth'],
                by_task={k:v.tolist() for k,v in z.items()},
                totals={k:v.sum(axis=-1).tolist() for k,v in z.items()})


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3])),allow_nan=False,indent=2))
