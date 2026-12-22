"""Where do copies take simulator time and receive loss weight within each task?"""
from pathlib import Path
import json
import sys
import numpy as np

from copy_traffic import physical,rollout_mass,verified
from score_report import audit_starts,segments
from search_training import pair
from search_trial import Trial,SCORED
from start_groups import group,training,TASKS,TAGS,N,CELLS
from state_risk import digest,load


def partition(cells,ends,empty,times,mass,counts,initial,slots,n,ticks):
    """Trace each constant-weight segment to the physical birth that produced it."""
    order,birth,clone,elapsed=physical(ends,empty,n,ticks)
    key,root,slot,path,done,failed,safety=ends[order].T
    cell=cells[slot]
    start,end,parent,s,d=times
    lane=(start==0).cumsum()-1
    j=np.searchsorted((birth%n)*(ticks+1)+birth//n,lane*(ticks+1)+start,side='right')-1
    assert (j>=0).all() and np.array_equal(lane,birth[j]%n)
    assert ((birth[j]//n<=start)&(start<end)&(end<=key[j]//n+1)).all()
    assert np.array_equal(slot[j],s) and np.array_equal(root[j],parent)
    assert ((d>1)|~clone[j]).all()
    np.testing.assert_array_equal(np.bincount(j,weights=end-start),elapsed)
    assert int(elapsed.sum())==n*ticks
    assert np.array_equal(np.sort(birth[~clone]),initial)
    assert np.array_equal(slot[~clone][np.argsort(birth[~clone])],slots)
    credit=np.bincount(j,weights=mass,minlength=len(root))
    live_root=np.unique(root[done==0])
    idx=np.searchsorted(initial,live_root)
    np.testing.assert_array_equal(initial[idx],live_root)
    closed=np.ones(len(initial),bool)
    closed[idx]=False
    fork_age=birth[clone]//n-root[clone]//n
    assert ((1<=fork_age)&(fork_age<350)).all()
    r=dict(new_starts=group(cells[slots]),closed_roots=group(cells[slots[closed]]),
           steps=group(cell,elapsed),failures=group(cell,failed),
           copies=group(cell[clone]),copied_steps=group(cell[clone],elapsed[clone]),
           copy_failures=group(cell[clone],failed[clone]),copy_safety=group(cell[clone],safety[clone]),
           loss_mass=group(cell,credit),copy_loss_mass=group(cell[clone],credit[clone]),
           age_total=group(cell[clone],fork_age),before_32=group(cell[clone],fork_age<32),
           after_100=group(cell[clone],fork_age>=100))
    for field,k in [('steps',0),('failures',1)]:
        np.testing.assert_array_equal(r[field],group(cells,counts[:,k]))
    return r


def worker(root,t,rank,record):
    f=t.folder(root/'target20')
    name=f'tree-{t.seeds[rank]}.pt'
    paths=[f/name,f/f'tree-{t.updates}-{rank}.pt']
    assert [digest(p) for p in paths]==[record['record'],record['split']]
    a,d=map(load,paths)
    ticks=t.updates*32
    assert a['ticks']==d['ticks']==ticks and a['seed']==t.seeds[rank]
    assert d['rank']==rank and d.get('method','score')==t.name
    assert a['slots']['tags']==list(TAGS)
    cells=a['slots']['cells'].numpy()
    cap=d['capacity'].numpy()
    ends=d['ends'].numpy()
    discarded=d['discarded'].numpy()
    events=d['rows'][:,:-1].numpy().astype(np.int32)
    initial,slots,_=audit_starts(a,cap,cells,ends,discarded,N,ticks,d['tail'].numpy())
    spans=segments(initial,slots,events,discarded,ends,N,ticks)
    mass=rollout_mass(spans,cap,cells,d['mass'].numpy(),N,ticks)
    counts=a['slots']['counts'].numpy().sum(0)
    from tree_slots import SLOT_FIELDS
    assert list(SLOT_FIELDS)==a['slots']['fields']
    return partition(cells,ends,discarded,spans,mass,counts[:,[0,SLOT_FIELDS.index('failed')]],
                     initial,slots,N,ticks)


def run(root,source):
    data=json.loads(source.read_text())
    m=data['method']
    assert m in SCORED
    t=Trial(m,data['first'],1000)
    a,b=(verified(Path('.'),v) for v in (t.control,t))
    pair(a,b)
    assert 'proposal_mix' not in b, 'non-uniform reset weights require a different reconstruction'
    assert data['control']==a['model']['sha'] and data['candidate']==b['model']['sha']
    assert data['reports']==[digest(Path(v.stem+'.json')) for v in (t.control,t)]
    ref=training(root/'target20',a)['cells']
    left,right=[worker(root,t,j,b['ranks'][j]) for j in range(2)]
    z={k:left[k]+right[k] for k in left}
    for key,col in [('ordinary_closed_roots','done'),('ordinary_failures','failed'),('ordinary_steps','steps')]:
        z[key]=np.array([r[col] for r in ref])
    for i,task in enumerate(TASKS):
        baseline=data['tasks'][task]
        for k in z.keys()&baseline.keys():
            u=z[k][i::5].sum()
            if k.endswith('mass'):
                np.testing.assert_allclose(u,baseline[k],rtol=2e-10,atol=1e-7)
            else:
                assert u==baseline[k]
    assert (z['copy_safety']<=z['copy_failures']).all()
    assert (z['before_32']+z['after_100']<=z['copies']).all()
    assert (z['closed_roots']<=z['new_starts']).all()
    assert z['steps'].sum()==z['ordinary_steps'].sum()==262144000
    return dict(source=digest(source),method=m,first=t.first,order='tag * 5 + task',
                tasks=list(TASKS),tags=list(TAGS),cells=[{
                    k:(float if k.endswith('mass') else int)(v[i]) for k,v in z.items()}
                    for i in range(CELLS)])


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2])),allow_nan=False,indent=2))
