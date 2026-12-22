"""Offline ablation of averaging in GAE on the same realized rollout.

No actions are changed. Original-lane continuation is a reference estimator
on the branched data. It is not the trajectory an unsplit policy would see.
"""
from pathlib import Path
import argparse
import json

import numpy as np
import torch

from advantage_check import sha_file
from advantage_trace import FIELDS
from score_audit import FIELDS as FORK, LEAVES, DISCARD
from search_trial import Trial,SCORED
from state_risk import digest, load


def roots(ends):
    """Classify starts, excluding right-censored families from the outcome table."""
    _,root,_,path,done,fail,safety=ends.T
    assert ((safety>=0)&(safety<=fail)&(fail<=done)&(done<=1)).all()
    assert (path>=1).all() and (path<=32).all()
    idx=np.unique(root,return_inverse=True)[1].ravel()
    leaves=np.bincount(idx)
    sizes=np.bincount(idx,weights=1./path)
    assert (leaves<=32).all()
    np.testing.assert_allclose(sizes,1.,rtol=0,atol=1.e-12)
    finished=leaves==np.bincount(idx,weights=done)
    nbad=np.bincount(idx,weights=fail)
    unsafe=np.bincount(idx,weights=safety)
    assert (nbad<=leaves).all()
    def group(mask):
        ok=mask&finished
        data=dict(starts=int(mask.sum()),censored=int((mask&~finished).sum()),
                  complete=int(ok.sum()),success_only=int((ok&(nbad==0)).sum()),
                  failure_only=int((ok&(nbad==leaves)).sum()),
                  mixed=int((ok&(nbad>0)&(nbad<leaves)).sum()),
                  success_and_safety=int((ok&(unsafe>0)&(nbad<leaves)).sum()))
        assert data['complete']==data['success_only']+data['failure_only']+data['mixed']
        return data
    return {name:group(m) for name,m in (
        ('single',leaves==1),('branched',leaves>1),('two',leaves==2),
        ('three_to_eight',(leaves>=3)&(leaves<=8)),('nine_to_32',leaves>=9))}


def restore(x,events,dropped,ends,offset,discount):
    """x[update,step,lane] contains the raw pooled advantage of each action."""
    x=np.ascontiguousarray(x)
    b,h,n=x.shape
    assert h==32 and x.dtype==np.float64 and 0<discount<=1 and offset>=0
    assert offset%32==0 and np.isfinite(x).all()
    flat=x.ravel()
    t,j,_,_,_,_,k,copies,_=events.T
    t=t-offset
    src=t*n+j
    dst=dropped[:,0]-offset*n
    assert ((t>=0)&(t<b*h)&(j>=0)&(j<n)&(2<=k)&(k<=8)&(k==copies+1)).all()
    assert ((dst>=0)&(dst<flat.size)).all()
    assert np.array_equal(dst//n,np.repeat(t,copies))
    assert np.array_equal(dropped[:,2],np.repeat(j,copies))
    assert np.unique(np.concatenate((src,dst))).size==len(src)+len(dst)
    # Mean of the original lane and its copies, minus the original.
    diff=(flat[src]+np.add.reduceat(flat[dst],copies.cumsum()-copies))/k-flat[src]
    live=np.ones(x.shape,dtype=bool)
    end=ends[:,0]-offset*n
    assert ((end>=0)&(end<flat.size)).all()
    live.ravel()[end]=ends[:,4]==0
    active=t%h!=0
    i=src[active]
    assert live.ravel()[i-n].all()
    q=dst[(dst//n)%h!=0]
    assert not live.ravel()[q-n].any()
    # For an action at step u, propagate the change on its own lane only.
    # diff uses the observed (already pooled) child advantages. At a deeper
    # fork the original lane's own correction is added by this recursion.
    shift=np.zeros_like(x,order='C')
    prefix=np.zeros(x.shape,dtype=bool)
    shift.ravel()[i-n]=-diff[active]
    prefix.ravel()[i-n]=True
    for u in range(h-2,-1,-1):
        shift[:,u]=discount*live[:,u]*(shift[:,u]+shift[:,u+1])
        prefix[:,u]=live[:,u]&(prefix[:,u]|prefix[:,u+1])
    assert not shift[~prefix].any() and not shift[~live].any()
    return shift,prefix,diff[active]


def standardize(x):
    return (x-x.mean((1,2),keepdims=True))/(x.std((1,2),ddof=1,keepdims=True)+1.e-8)


def measure(x,weight,shift,prefix,delta):
    # Same per-worker normalization as the pinned full-coverage PPO loss.
    coef=(weight/weight.mean((1,2),keepdims=True)).astype(np.float32).astype(np.float64)
    assert (coef>0).all() and np.isfinite(coef).all()
    a=standardize(x)
    b=standardize(x+shift)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    change=(a<0)&(b>0)|(a>0)&(b<0)
    return dict(actions=x.size,prefixes=int(prefix.sum()),events=len(delta),
                abs_event_delta=float(np.abs(delta).sum()),
                shift_sq=float((coef*shift**2).sum()),raw_sq=float((coef*x**2).sum()),
                mass=float(coef.sum()),prefix_mass=float(coef[prefix].sum()),
                cross_mass=float(coef[change].sum()),prefix_cross_mass=float(coef[prefix&change].sum()),
                changed_sq=float((coef*(b-a)**2).sum()),
                prefix_changed_sq=float((coef[prefix]*(b[prefix]-a[prefix])**2).sum()),
                original_sq=float((coef*a**2).sum()))


def total(rows):
    assert rows and all(r.keys()==rows[0].keys() for r in rows)
    return {k:sum(r[k] for r in rows) for k in rows[0]}


def summary(rows):
    d=total(rows)
    def rel(x,y):
        return (d[x]/d[y])**.5 if d[y] else None
    d.update(prefix_share=d['prefixes']/d['actions'],
             prefix_coefficient_share=d['prefix_mass']/d['mass'],
             raw_relative_rms=rel('shift_sq','raw_sq'),
             standardized_relative_rms=rel('changed_sq','original_sq'),
             standardized_cross=d['cross_mass']/d['mass'],
             standardized_outside_prefix_sq=d['changed_sq']-d['prefix_changed_sq'])
    return d


def measure_rank(data,tree,discount=.995*.9,block=8):
    assert data.dtype==torch.float32 and data.shape[1:3]==(3,32)
    assert tree['fields']==list(FORK) and tree['leaf_fields']==list(LEAVES)
    assert tree['discard_fields']==list(DISCARD) and tree['ticks']==32*len(data)
    n=data.shape[3]
    e=tree['rows'][:,:-1].numpy().astype(np.int64)
    d=tree['discarded'].numpy()
    z=tree['ends'].numpy()
    assert (np.diff(e[:,0])>=0).all() and (np.diff(z[:,0])>0).all()
    counts=np.r_[0,e[:,7].cumsum()]
    assert counts[-1]==len(d)
    # Split blocks at rollout boundaries, never at an arbitrary physical time.
    chunks=[]
    for i in range(0,len(data),block):
        stop=min(i+block,len(data))
        l,r=np.searchsorted(e[:,0],[i*32,stop*32])
        p,q=np.searchsorted(z[:,0],[i*32*n,stop*32*n])
        observed=data[i:stop,0].numpy().astype(np.float64)
        w=data[i:stop,2].numpy().astype(np.float64)
        args=restore(observed,e[l:r],d[counts[l]:counts[r]],z[p:q],i*32,discount)
        chunks.append(measure(observed,w,*args))
    return total(chunks),roots(z)


def run(root,trial,checked):
    proof=Path(trial.stem+'.json')
    report=json.loads(proof.read_text())
    adv=json.loads(checked.read_text())
    assert trial.name in SCORED and report['stem']==adv['name']==trial.stem
    assert report['solver_faults']==0 and report['log']==digest(Path(trial.stem+'.log'))
    assert adv['proof']==digest(proof) and report['model']['sha']==adv['model']
    base=trial.folder(root)
    records=[]
    families=[]
    sources=[]
    for rank,(seed,r,s) in enumerate(zip(trial.seeds,report['ranks'],adv['sources'],strict=True)):
        raw=base/f'advantages-{seed}.pt'
        forks=base/f'tree-{trial.updates}-{rank}.pt'
        assert digest(forks)==r['split'] and sha_file(raw)==s['trace']
        assert r['seed']==s['seed']==seed and r['coverage']==s['coverage']
        a=load(raw)
        tree=load(forks)
        assert a['fields']==list(FIELDS) and a['seed']==seed and a['name']==trial.stem
        assert a['data'].shape==(trial.updates,3,32,4096) and tree['rank']==rank
        num,out=measure_rank(a['data'],tree)
        assert out['single']['starts']+out['branched']['starts']==r['forks']['starts']
        assert out['branched']['starts']==sum(r['forks']['leaves_per_start'][1:])
        records.append(num)
        families.append(out)
        sources.append(dict(seed=seed,tree=r['split'],trace=s['trace'],totals=num,roots=out))
        del a,tree
    d=summary(records)
    n=sum(s['prefix_events'] for s in report['trace'])
    diff=sum(s['prefix_events']*s['mean_abs_change'] for s in report['trace'])
    assert n==d['events'] and d['actions']==report['total']['steps']
    # GPU pooling uses float32 GAE before adding and removing the value.
    # The trace stores the resulting float32 returns minus those values.
    assert abs(diff-d['abs_event_delta'])/n<1.e-6
    return dict(name=trial.stem,model=adv['model'],training=adv['proof'],advantage=digest(checked),
                sources=sources,summary=d,gamma=.995,lam=.9,
                mean_pool_abs_logged=diff/n,mean_pool_abs_recovered=d['abs_event_delta']/n,
                roots={k:total([r[k] for r in families]) for k in families[0]})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('first',type=int)
    parser.add_argument('updates',type=int)
    parser.add_argument('advantage',type=Path)
    parser.add_argument('--method',choices=SCORED,default='score')
    a=parser.parse_args()
    t=Trial(a.method,a.first,a.updates)
    print(json.dumps(run(a.root,t,a.advantage),indent=2,allow_nan=False))
