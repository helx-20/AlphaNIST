"""Hold original conditions fixed when contrasting the two test windows."""
import numpy as np
from probe_stats import intervals

SEED=118912
AGES=(85,86,91,92)
LABELS=('www','wrr','rww','rrr')
ORDER=tuple((k,a) for a in AGES for k in LABELS)
LATE=ORDER[8:]
PARTS=('total','network','noise','interaction')


def decomposed(x):
    assert x.shape[-1]==len(ORDER) and np.isfinite(x).all()
    assert x.dtype.kind=='f'
    ww,wr,rw,rr=np.moveaxis(x.reshape(*x.shape[:-1],4,4),-1,0)
    delta=ww-rr
    net=(wr-rr+ww-rw)/2.
    noise=(rw-rr+ww-wr)/2.
    cross=(ww-rw)-(wr-rr)
    np.testing.assert_allclose(net+noise,delta,atol=1.e-12)
    out={}
    edges={}
    for name,terms in zip(PARTS,(delta,net,noise,cross),strict=True):
        a=terms[...,:2].mean(-1)
        b=terms[...,2:].mean(-1)
        out[name+'_early']=a
        out[name+'_late']=b
        out[name+'_change']=b-a
    for i,age in enumerate(AGES):
        for k,v in [('netR',wr-rr),('netW',ww-rw),('noiseR',rw-rr),('noiseW',ww-wr),('total',delta)]:
            edges[k+str(age)]=v[...,i]
    return out,edges


def draw_by_task(matrix,slots,reps):
    """Stratified slot resampling. Each replicate shares all outcomes, methods and ages."""
    assert matrix.ndim==4 and slots.shape==matrix.shape[:-1]
    assert matrix.shape[:2]==(5,5) and np.isin(matrix,[-1,0,1]).all()
    assert slots.dtype.kind in 'iu' and slots.min()>=0 and reps>=100 and reps%100==0
    rng=np.random.default_rng(SEED)
    x=np.zeros((5,reps,matrix.shape[-1]))
    for bank,where in zip(matrix,slots,strict=True):
        for i,(y,key) in enumerate(zip(bank,where,strict=True)):
            unique,inv=np.unique(key,return_inverse=True)
            n=np.bincount(inv)
            sums=np.stack([np.bincount(inv,weights=a) for a in y.T],axis=1)
            for j in range(0,reps,100):
                pick=rng.integers(0,len(n),size=(100,len(n)))
                # Count multiplicities once per block, including slots that never change outcomes.
                copies=np.stack([np.bincount(v,minlength=len(n)) for v in pick]).astype(float)
                denom=copies@n
                assert np.array_equal(denom,n[pick].sum(1))
                x[i,j:j+100]+=(copies@sums)/denom[:,None]
    return x*20.


def estimate(y,slots,reps=5000):
    assert y.shape==(*slots.shape,len(ORDER)) and slots.shape[:2]==(5,5) and np.isin(y,[0,1,2]).all()
    counts=np.stack([(y==k).sum((0,2)) for k in range(3)])
    assert counts.shape==(3,5,len(ORDER)) and (counts.sum(0)==slots.size//5).all()
    hits=(y==0)
    # Exercise the identity on the paired trials, and also for safety failures and timeouts.
    components,edges=decomposed(hits.astype(float))
    point,direct=decomposed(counts[0].sum(0)*(100./slots.size))
    table,_=decomposed(counts.astype(float))
    boot,_=decomposed(draw_by_task(hits,slots,reps).mean(0))
    result=intervals(point,boot,tuple(point))
    for k,row in result['items'].items():
        np.testing.assert_allclose(components[k].mean()*100.,row['pp'],atol=2e-12,rtol=0)
        np.testing.assert_allclose(table[k].sum(0),0,atol=2e-10)
        row['tasks_by_outcome']=table[k].tolist()
        row['total_by_outcome']=table[k].sum(1).tolist()
    for k,v in edges.items():
        np.testing.assert_allclose(v.mean()*100.,direct[k],atol=2e-12,rtol=0)
    return dict(**result,direct={k:dict(pp=float(direct[k]),won=int((v==1).sum()),lost=int((v==-1).sum()))
                                 for k,v in edges.items()},counts=counts.tolist(),draws=reps,seed=SEED)
