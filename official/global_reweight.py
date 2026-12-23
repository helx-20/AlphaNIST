"""Recover complete reset cohorts on the two physical cards. Evaluation outcomes never enter this module."""
from pathlib import Path
import json
import sys

import numpy as np
import torch

from fixed_five import TASKS
from global_cohorts import ARMS,SEEDS,WIDTH,SIZE,inspect
from pool_evidence import inputs
from state_risk import digest,load


def weights(t,slot,p,tables,edges):
    assert tables.shape==(len(edges)+1,len(p))
    assert np.all(np.diff(edges)>0) and np.isfinite(tables).all() and tables.min()>0
    assert abs(p.sum()-1)<1.e-10 and p.min()>0 and np.max(abs(tables.sum(1)-1))<1.e-10
    assert t.shape==slot.shape and slot.dtype.kind in 'iu' and t.dtype.kind in 'iu'
    assert slot.min()>=0 and slot.max()<len(p)
    version=np.searchsorted(edges,t,side='left')
    return p[slot]/tables[version,slot]


def accumulate(row,task,p,tables,edges,first,last,split,*,uniform=False):
    # A birth at t can first terminate on step t and last terminate on t+349.
    assert 0<=first<=last
    lo,hi=np.searchsorted(row['when'],[first,last+1])
    assert 0<=lo<hi<=len(row['when'])
    keep=(row['birth']>=first)&(row['birth']<=last)
    assert np.array_equal(keep,(row['where']>=lo)&(row['where']<hi))
    idx=row['where'][keep]-lo
    slot=row['slots'][lo:hi]
    assert np.array_equal(slot[idx],row['slot'][keep])
    assert (row['terminal'][keep]<last+350).all()
    w=weights(row['when'][lo:hi],slot,p,tables,edges)
    # The simulator stored float32 products. Recover the exact branch multiplier.
    choices=np.array([.25,.5,1.,4/3] if split else [1.])
    candidates=w[idx,None].astype(np.float32)*choices.astype(np.float32)[None]
    match=candidates==row['weight'][keep,None]
    assert (match.sum(1)==1).all()
    coeff=choices[match.argmax(1)]
    assert np.bincount(idx,weights=coeff).max()<=4/3+1.e-7
    group=task[slot]
    k=group[idx]
    safety=row['safety'][keep]
    def tot(a,v=None):
        return np.bincount(a,weights=v,minlength=5)
    if uniform:
        # Within a task the ratio is exactly constant here. Summing millions of
        # copies in order otherwise loses precision in (sum w)^2 <= n * sum w^2.
        assert not split and not len(edges) and (tables==1./len(p)).all()
        assert np.array_equal(np.unique(task),np.arange(5))
        unit=p[np.unique(task,return_index=True)[1]]*len(p)
        assert np.array_equal(w,unit[group])
        n=tot(group)
        return np.stack([n,n*unit,n*(unit*unit),tot(k),tot(k,coeff),
                         tot(k,coeff*safety)*unit,tot(k,coeff*(1-safety))*unit])
    return np.stack([tot(group),tot(group,w),tot(group,w*w),tot(k),tot(k,coeff),
                     tot(k,coeff*w[idx]*safety),tot(k,coeff*w[idx]*(1-safety))])


def summarize(counts):
    n,w,w2,paths,qbad,pbad_safe,pbad_time=counts
    assert counts.shape==(7,5) and np.isfinite(counts).all() and counts.min()>=0
    assert n.min()>0 and w.min()>0 and w2.min()>0
    bad=pbad_safe+pbad_time
    assert (bad<w).all()
    assert (w*w<=n*w2+1.e-6*n).all()
    rows=dict(starts=n.astype(np.int64).tolist(),base_mass=w.tolist(),
              failure_paths=paths.astype(np.int64).tolist(),branch_mass=qbad.tolist(),
              estimated_raw_by_task=(qbad/n).tolist(),estimated_target_by_task=(bad/w).tolist(),
              safety_by_task=(pbad_safe/w).tolist(),timeout_by_task=(pbad_time/w).tolist())
    return dict(resets=int(n.sum()),failed_paths=int(paths.sum()),branch_failures=float(qbad.sum()),
                sampled=float(qbad.sum()/n.sum()),target_macro=float(np.mean(bad/w)),
                safety_macro=float(np.mean(pbad_safe/w)),timeout_macro=float(np.mean(pbad_time/w)),
                target_ratio=float(bad.sum()/w.sum()),target_ht=float(bad.sum()/n.sum()),
                weight_mean=float(w.sum()/n.sum()),weight_ess=float(w.sum()**2/w2.sum()),
                task=rows)


def run(folder,m,n):
    assert m in ARMS and n in (36,5000)
    tag=f'Search{m.capitalize()}S66U{n}'
    a=folder/f'{tag}.json'
    b=folder/f'cohort63{n}{m}.json'
    report=json.loads(a.read_bytes())
    proof=json.loads(b.read_bytes())
    assert proof['method']==m and proof['source']==digest(a) and proof['tasks']==list(TASKS)
    assert report['log']==digest(folder/f'{tag}.log') and report['stem']==tag
    assert not report['solver_faults'] and report['updates']==n
    arm=report['arm']
    tasks,_,p,q=inputs(folder)
    ticks=32*n
    windows={'full':(0,ticks-350)}
    if n==5000:
        windows.update({str(j+55):(j*32000+int(j>0),(j+1)*32000-350) for j in range(5)})
        # Exactly 3,200 consecutive birth steps with a full 350-step horizon.
        windows['latest']=(ticks-350-3199,ticks-350)
    matched={k:[] for k in windows}
    for seed,data in zip(SEEDS,report['ranks'],strict=True):
        r=inspect(folder,tag,arm,seed,data,p,q,ticks,m=='flatplain')
        origin=folder/'target20'/'search'/tag/f'{arm}-{seed}.pt'
        draw=load(origin)['draw_summary']
        edges=draw.get('after',[])
        tables=draw['versions'].numpy() if 'versions' in draw else q[None]
        assert len(edges)==0 or (edges[0]>0 and edges[-1]<ticks)
        if m=='flatplain':
            assert len(tables)==1 and np.all(tables==1./SIZE)
        for k,(lo,hi) in windows.items():
            matched[k].append(accumulate(r,tasks,p,tables,edges,lo,hi,arm=='tree',uniform=m=='flatplain'))
    out={}
    for k,(lo,hi) in windows.items():
        result=summarize(np.sum(matched[k],axis=0))
        if k!='latest':
            target=proof['resolved'] if k=='full' else proof['windows'][int(k)-55]['resolved']
            assert (target['first_birth'],target['last_birth'])==(lo,hi)
            assert target['starts']==result['resets'] and target['paths']==result['failed_paths']
            np.testing.assert_allclose(target['mass'],result['target_ht']*result['resets'],rtol=2.e-7,atol=1.e-6)
        if arm=='control':
            assert result['branch_failures']==result['failed_paths']
        if m=='flatplain':
            np.testing.assert_allclose(result['task']['estimated_raw_by_task'],
                                       result['task']['estimated_target_by_task'],rtol=1.e-7)
        out[k]=dict(first=lo,last=hi,**result)
    return dict(method=m,updates=n,cohort=digest(b),training=digest(a),tasks=list(TASKS),windows=out)


if __name__=='__main__':
    assert len(sys.argv)==4
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3])),allow_nan=False,indent=2))
