"""Training-only split strength diagnostic with the policy frozen at the official 54k."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from fixed_five import TASKS
from pool_catalog import WIDTH,SEEDS,SIZE
from pool_evidence import inputs,starts,births
from pool_publish import OFFICIAL,BANK,REFERENCE,INITIAL,MATERIAL
from state_risk import load,digest

DIVISORS=(0,200,100,50)
TICKS=6400
FIELDS=('steps','completed','failed','safety','mass','squared','w_completed','w_failed','w_safety','by100')


def weighted(d,m,at,slot,tasks,p,q,divisor):
    a=d.numpy()
    assert a.dtype==np.float64 and a.shape==(int(m[:,2].sum()),6) and np.isfinite(a).all()
    root,index,task,safe,end=z=a[:,:5].astype(np.int64).T
    assert np.array_equal(z.T,a[:,:5]) and (z>=0).all() and safe.max()<=1
    assert np.array_equal(task,tasks[index])
    assert (np.diff(end)>0).all() and end.max()<WIDTH*TICKS
    assert ((end//WIDTH>=root//WIDTH)&(end//WIDTH-root//WIDTH<350)).all()
    assert ((end//WIDTH-root//WIDTH)[safe==0]==349).all()
    births(at,slot,root,index)
    next_reset=end+WIDTH
    assert np.isin(next_reset,at,assume_unique=True).all()
    if not divisor:
        assert np.array_equal(end%WIDTH,root%WIDTH)
    w=a[:,5]
    assert w.min()>0 and w.max()<2.8
    base=(p[index]/q[index]).astype(np.float32)
    multipliers=np.array([.25,.5,1.,4/3] if divisor else [1.],np.float32)
    compatible=(base[:,None]*multipliers[None,:])==w[:,None]
    assert compatible.sum(1).min()==compatible.sum(1).max()==1
    group=np.argmax(compatible,axis=1)
    roots,first,inverse,num=np.unique(root,return_counts=True,return_index=True,return_inverse=True)
    assert num.max()<=(4 if divisor else 1)
    assert (np.bincount(inverse,weights=multipliers[group])<=4/3+1.e-7).all()
    for k,values in [(2,np.ones(len(w))),(3,safe),(7,w),(8,w*safe)]:
        np.testing.assert_allclose(m[:,k],np.bincount(task,weights=values,minlength=5),rtol=1.e-10,atol=1.e-8)
    by_root=np.bincount(inverse,weights=w)
    return dict(distinct=np.bincount(task[first],minlength=5),
                root_square=float(by_root@by_root),path_square=float(w@w),
                multiplicity=np.bincount(num,minlength=5)[1:],failure_slots=np.unique(index),
                by_weight=(np.bincount(group,minlength=4) if divisor else np.array([0,0,len(group),0])))


def worker(seed,divisor,ref):
    tasks,_,p,q=ref
    stem=f'pressure63a-{seed}-{divisor}'
    path=Path(stem+'.pt')
    log=Path(stem+'.log')
    data=load(path)
    assert (data['seed'],data['quota'],data['steps'])==(seed,divisor,TICKS*WIDTH)
    assert (data['bank'],data['reference'],data['model'])==(BANK,REFERENCE,OFFICIAL)
    assert data['material']==MATERIAL and data['initial']==INITIAL[SEEDS.index(seed)]
    h=digest(path)
    lines=log.read_text().splitlines()
    def rows(k):
        return [v for v in lines if v.startswith(k+' ')]
    assert rows('END_EXPOSURE')==['END_EXPOSURE '+h]
    assert rows('POOL_TABLE')==[f'POOL_TABLE {seed} {BANK} {SIZE}']
    assert len(rows('FIVE_OFFICIAL'))==1 and rows('CAP')==['CAP 0.0']
    start,=rows('CONTINUE')
    assert digest(Path(start.split()[1]))==OFFICIAL and start.split()[2:4]==['next','54001']
    assert not any('SOLVER_FAULT' in v or v.startswith(('Traceback','RuntimeError','POOL_UPDATE ','STAGED ')) for v in lines)
    draws=data['draws']
    at,slot,u=starts(draws,seed,TICKS,tasks,p,q)
    m=data['counts'].numpy()
    assert m.shape==(5,len(FIELDS)) and np.isfinite(m).all() and m.min()>=0
    assert np.array_equal(m[:,[0,1,2,3,9]],m[:,[0,1,2,3,9]].astype(int))
    assert m[:,0].sum()==TICKS*WIDTH and m[:,1].sum()+WIDTH==len(at)
    assert np.all(m[:,2]>=m[:,3]) and np.all(m[:,1]>=m[:,9]+m[:,2])
    moves=data['moves'].numpy()
    live=data['last'].numpy()
    assert moves.shape==(5,5) and moves.min()>=0 and live.shape==(5,) and live.min()>=0
    assert (moves.sum()>0)==bool(divisor) and live.sum()==WIDTH
    assert np.array_equal(np.asarray(draws['draws'])+moves.sum(1)-moves.sum(0),m[:,1]+live)
    failures=data['failures']
    ends=failures[:,4].numpy().astype(np.int64)
    proof=weighted(failures,m,at,slot,tasks,p,q,divisor)
    expected=[]
    for t in range(800,TICKS+1,800):
        finished=int(np.searchsorted(at//WIDTH,t,side='right')-WIDTH)
        failed=int(np.searchsorted(ends,t*WIDTH))
        expected.append(f'EXPOSURE {seed} {divisor} {t} {finished} {failed}')
    assert rows('EXPOSURE')==expected
    info=dict(seed=seed,sha=h,log=digest(log),starts=len(at),failed=len(ends),
              distinct=int(proof['distinct'].sum()),moves=int(moves.sum()),weighted_failed=float(m[:,7].sum()))
    return dict(**proof,m=m,moves=moves,info=info,slot=slot,u=u)


def merge(parts):
    def total(k):
        return np.sum([r[k] for r in parts],axis=0)
    m=total('m')
    matrix=total('moves')
    n,d,f,s,w,w2,done,bad,unsafe,early=m.sum(0)
    roots=total('distinct')
    counts=total('multiplicity')
    slots=np.unique(np.concatenate([v['failure_slots'] for v in parts]))
    assert n==2*WIDTH*TICKS and counts.sum()==roots.sum() and counts@np.arange(1,5)==f
    assert f==total('by_weight').sum() and roots.sum()>=len(slots)
    assert 0<bad<=done and 0<unsafe<=bad and 0<w*w<=w2*n
    return dict(workers=[v['info'] for v in parts],steps=int(n),completed=int(d),failed=int(f),safety=int(s),
                timeout=int(f-s),distinct=int(roots.sum()),repeat=int(f-roots.sum()),failure_slots=len(slots),
                failures_per_10k=f*10000/n,distinct_per_10k=roots.sum()*10000/n,by100=int(early),
                weighted_failed=bad,weighted_completed=done,weighted_rate=bad/done,
                failed_path_ess=float(bad**2/total('path_square')),
                failed_root_ess=float(bad**2/total('root_square')),
                weighted_safety=unsafe/done,weighted_timeout=(bad-unsafe)/done,
                step_ess_fraction=w*w/(w2*n),copies=int(matrix.sum()),cross=int(matrix.sum()-matrix.trace()),
                matrix=matrix.tolist(),multiplicity=counts.tolist(),by_weight=total('by_weight').tolist(),
                distinct_by_task=roots.tolist(),totals_by_task=m.tolist())


def run(root):
    ref=inputs(root)
    common=[]
    results={}
    series={q:[] for q in DIVISORS}
    for seed in SEEDS:
        sample={q:worker(seed,q,ref) for q in DIVISORS}
        shared=min(len(v['u']) for v in sample.values())
        for q,v in sample.items():
            assert all(np.array_equal(sample[0][k][:shared],v[k][:shared]) for k in ('u','slot'))
            series[q].append(v)
        common.append(shared)
    for q in DIVISORS:
        results[str(q)]=merge(series[q])
    return dict(parent=OFFICIAL,bank=BANK,reference=REFERENCE,tasks=list(TASKS),columns=list(FIELDS),
                same_draws=common,weights=['1/4','1/2','1','4/3'],diagnostics=results)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
