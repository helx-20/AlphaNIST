"""Simultaneous error bands and late-versus-first changes on matched trials."""
import json
import sys
from pathlib import Path
import numpy as np
from five import TASKS
from light_curve import details, info, decision
from matched import audit,sha


def bootstrap(matrix,slots):
    """Same 5,000 draws as matched.compare, shared across every column."""
    assert matrix.ndim==3 and matrix.shape[:2]==slots.shape and slots.shape[0]==len(TASKS)
    assert np.isfinite(matrix).all() and matrix.shape[2]>0
    assert slots.dtype.kind in 'iu' and (slots>=0).all()
    rng=np.random.default_rng(7341)
    task_draws=[]
    for values,key in zip(matrix,slots,strict=True):
        ids,index=np.unique(key,return_inverse=True)
        count=np.bincount(index)
        sums=np.stack([np.bincount(index,weights=x) for x in values.T],axis=1)
        samples=[]
        # Draw complete slots, with multiplicity. Recompute the denominator
        # in each task, then give each task exactly one fifth of the mean.
        for _ in range(50):
            pick=rng.integers(0,len(ids),size=(100,len(ids)))
            totals=count[pick].sum(1)
            samples.append(np.stack([col[pick].sum(1) for col in sums.T],axis=1)/totals[:,None])
        task_draws.append(np.concatenate(samples,0))
    return 100*np.asarray(task_draws)


def curve_summary(start,control,tree,slots):
    """Fixed family of two comparisons at each matched post-start point."""
    n=len(control)
    assert n==len(tree) and n>=2
    for a in [start,*tree,*control]:
        assert a.shape==slots.shape and np.isin(a,[0,1]).all()
    m=np.stack(tree,axis=2).astype(float)-start[:,:,None]
    g=np.stack(tree,axis=2).astype(float)-np.stack(control,axis=2)
    values=np.concatenate((m,g),axis=2)
    estimates=100*values.mean(1)
    draws=bootstrap(values,slots)
    assert draws.shape==(5,5000,2*n)
    joint=draws.mean(0)
    mean=estimates.mean(0)
    maxima=np.max(np.abs(joint-mean),axis=1)
    width=float(np.percentile(maxima,95,method='higher'))
    def bar(a,b,band=False):
        assert np.ndim(a)==0 and b.shape==(5000,)
        row=dict(pp=float(a),interval=np.percentile(b,[2.5,97.5]).tolist())
        if band:
            row['simultaneous']=[float(a-width),float(a+width)]
        return row
    out={}
    for k,index in [('method_vs_start',0),('method_vs_ordinary',n)]:
        out[k]=[bar(mean[j],joint[:,j],True) for j in range(index,index+n)]

    def late(array):
        def change(x):
            return x[...,-2:].mean(-1)-x[...,0]
        s=change(estimates@array)
        r=change(draws@array)
        return {**{name:bar(x,y) for name,x,y in zip(TASKS,s,r,strict=True)},
                'macro':bar(s.mean(),r.mean(0))}
    # Changes in the split-minus-start curve equal changes in the split rate.
    # Ordinary minus start is the difference between the two series.
    basis=np.eye(n)
    zero=np.zeros_like(basis)
    method=np.vstack((basis,zero))
    gap=np.vstack((zero,basis))
    recent=dict(method=late(method),ordinary=late(method-gap),gap=late(gap))
    return dict(points=n,replicates=len(joint),width_pp=width,curves=out,
                first=1000,last=[1000*(n-1),1000*n],late_minus_first=recent)


def run(bank,curve):
    pairs=curve['compared']
    n=len(pairs)
    assert n>=2
    labels=[('start',0)]+[(k,j) for k in ('control','tree') for j in range(1,n+1)]
    inputs=[info(k,j) for k,j in labels]
    keys,paths,meta=zip(*inputs,strict=True)
    digest,stats,ys,slots=audit(bank,paths,keys)
    assert digest==curve['bank'] and slots.size==curve['n_trials']==20480
    assert list(TASKS)==curve['tasks']
    hashes={}
    for (arm,j),key,y,policy in zip(labels,keys,ys,meta,strict=True):
        saved=curve['models'][arm+str(j) if j else arm]
        assert saved['key']==key and saved['record']==sha(bank/(key+'.json'))
        src=json.loads((bank/(key+'.json')).read_text())
        data=details(src['trials'],stats[key],policy,y)
        assert all(saved[field]==v for field,v in data.items())
        hashes[key]=policy['sha']
    c,t=ys[1:n+1],ys[n+1:]
    assert decision(c,t,slots)==curve['decision']
    d=curve_summary(ys[0],c,t,slots)
    for j in range(n):
        row=curve['models']['tree'+str(j+1)]
        for k,ref in [('method_vs_ordinary',pairs[j]['macro']),('method_vs_start',row['vs_start']['macro'])]:
            r=d['curves'][k][j]
            for field in ('pp','interval'):
                np.testing.assert_allclose(r[field],ref[field],atol=1e-10,rtol=0)
    return dict(bank=digest,models=hashes,**d)


if __name__=='__main__':
    data=run(Path(sys.argv[1]),json.loads(Path(sys.argv[2]).read_text()))
    print(json.dumps(data,indent=2,allow_nan=False))
