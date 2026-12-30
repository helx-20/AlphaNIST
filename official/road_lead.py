"""Reconcile the dynamic restart clock with every 4000-update receipt. Train-only description."""
import json,sys
from hashlib import sha256
from pathlib import Path
import numpy as np

FIRST='717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa'
COPIES='3be89f166559068d3812287e627562a21b15664363097e6bac4682023100645d'
TASKS=('gear_mesh_large','peg_insert_16mm','peg_insert_12mm','rod_insert_8mm','rj45')


def counts(d,shape):
    a=np.asarray(d)
    assert a.shape==shape and a.dtype.kind in 'iu' and (a>=0).all()
    return a.astype(np.int64)


def item(r):
    z=r['recovery']
    assert z['adaptive'] is True and z['category']==['regular','after_short','restart']
    assert z['metrics']==['steps','completed','success','safety','timeout']
    assert z['start_groups']==['fresh','after_short','eligible_fresh','restart']
    group=counts(z['per_group'],(3,5,5))
    assigned=counts(z['assigned'],(3,5))
    done=counts(z['by_lead'],(3,3))
    votes=counts(z['decisions'],(3,2,2))
    played=counts(z['starts'],(4,5))[3]
    assert (group[:,:,1]==group[:,:,2:].sum(2)).all()
    assert (done.sum(0)==group[2,:,2:].sum(0)).all()
    assert assigned.sum()==z['last_unplayed']+z['played'] and played.sum()==z['played']
    assert (played<=assigned.sum(0)).all() and (played>=group[2,:,1]).all()
    assert (assigned.sum(1)>=done.sum(1)).all()
    assert assigned.sum()-done.sum()<=4096
    assert (votes.sum(2)<=np.column_stack((done[:,0],done[:,1:].sum(1)))).all()
    assert group[:,:,0].sum()==4096*32*4000
    return group,assigned,done,votes,played


def summarize(group,assigned,done,votes,played):
    n=done.sum(1)
    f=done[:,1:].sum(1)
    assert (n>0).all() and (f>0).all() and f.sum()<n.sum()
    ok=votes[:,:,1]
    matrix=np.array([[ok[0,0],ok[0,1],0],[ok[1,0],0,ok[1,1]],[0,ok[2,0],ok[2,1]]])
    assert matrix.sum()==ok.sum()
    active=int(ok.sum()-matrix.trace())
    stale=int(votes[:,:,0].sum())
    other=int(n.sum()-votes.sum())
    assert active+matrix.trace()+stale+other==n.sum() and min(active,stale,other)>=0
    return dict(assignments=assigned.tolist(),starts=played.tolist(),completed=done.tolist(),
                decisions=votes.tolist(),next_lead=matrix.tolist(),switches=active,
                clipped=int(matrix.trace()),obsolete=stale,undesignated=other,
                restart_by_task=group[2].tolist(),played=int(played.sum()),pending=int(assigned.sum()-played.sum()),
                unfinished=int(played.sum()-n.sum()),done=int(n.sum()),failures=int(f.sum()),
                restart_frac=(n/n.sum()).tolist(),failure_frac=(f/f.sum()).tolist(),
                failure_rate=(f/n).tolist(),overall=float(f.sum()/n.sum()))


def separate(before,after):
    """Symmetric exact split of change in failures per completed restart."""
    p,q=(np.array(r['restart_frac']) for r in (before,after))
    a,b=(np.array(r['failure_rate']) for r in (before,after))
    mix=(q-p)*(b+a)/2
    within=(q+p)*(b-a)/2
    delta=after['overall']-before['overall']
    np.testing.assert_allclose(mix+within,q*b-p*a,atol=1.e-14)
    assert abs(delta-mix.sum()-within.sum())<1.e-14
    return dict(mix=mix.tolist(),rates=within.tolist(),net=delta)


def read(root,seed,parent):
    name=f'StepwiseGrowplainS{seed}U4000.json'
    raw=(root/name).read_bytes()
    d=json.loads(raw)
    age=88000+(seed-80)*2000
    assert d['age']==age and d['stem']==name[:-5] and d['parent']==parent
    assert d['reference']['copies']==COPIES and d['reference']['dataset']=='deepbag'
    assert d['updates']==d['entropy_on']==4000 and not d['entropy_off'] and not d['solver_faults']
    assert [r['seed'] for r in d['ranks']]==[seed,seed+1]
    assert d['model']['optimizer_steps']==20*(age+1)
    values=[np.add(*parts) for parts in zip(*(item(r) for r in d['ranks']),strict=True)]
    m=values[0].sum(0)
    t=d['total']
    assert m[:,0].sum()==t['steps']==1048576000
    assert m[:,1].sum()==t['completed'] and m[:,3].sum()==t['safety'] and m[:,4].sum()==t['timeout']
    assert t['safety']+t['timeout']==t['failed']
    np.testing.assert_array_equal(np.column_stack((m[:,:2],m[:,3]+m[:,4],m[:,3])),t['by_task'])
    return dict(**summarize(*values),end=age,input=name,sha=sha256(raw).hexdigest(),
                parent=parent,model=d['model']['sha']),values


def run(root,end):
    assert end in (100,116)
    chunks=[]
    data=[]
    p=FIRST
    for seed in range(80,80+(end-84)//2,2):
        r,v=read(root,seed,p)
        p=r['model']
        data.append(r)
        chunks.append(v)
    assert len(data)==(end-84)//4 and data[-1]['end']==1000*end
    assert len({r['model'] for r in data})==len(data)
    joined=summarize(*(np.sum(v,axis=0) for v in zip(*chunks,strict=True)))
    return dict(stages=data,levels=[2,4,8],tasks=TASKS,all=joined,until=end,
                first_last=separate(data[0],data[-1]),from100=separate(data[3],data[-1]) if end>100 else None)


if __name__=='__main__':
    print(json.dumps(run(Path(__file__).resolve().parent,int(sys.argv[1])),allow_nan=False,indent=2,sort_keys=True))
