"""Within-checkpoint joint intervals across both held-out comparisons and outcomes."""
import numpy as np

SEED=141290
CODES=('old','new','high')
PAIRS=(('new','old'),('high','old'),('high','new'))
LABELS=('success','unsafe','timeout')


def draw_by_task(matrix,slots,reps,seed=SEED):
    """Stratified slot resampling. Each replicate shares all outcomes, methods and ages."""
    assert matrix.ndim==4 and slots.shape==matrix.shape[:-1]
    assert matrix.shape[0] in (2,5) and matrix.shape[1]==5 and np.isin(matrix,[-1,0,1]).all()
    assert slots.dtype.kind in 'iu' and slots.min()>=0 and reps>=100 and reps%100==0
    rng=np.random.default_rng(seed)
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
    return x*(100./matrix.shape[0])



def intervals(points,draws,names):
    assert len(set(names))==len(names)>0 and set(points)==set(draws)
    val=np.array([points[k] for k in names])
    reps=np.stack([draws[k] for k in names],axis=-1)
    assert val.shape==(len(names),) and reps.ndim==2 and len(reps)>=100
    assert np.isfinite(val).all() and np.isfinite(reps).all()
    se=reps.std(0,ddof=1)
    ok=se>1.e-11
    q=None
    if ok.any():
        maxz=np.abs((reps[:,ok]-val[ok])/se[ok]).max(axis=1)
        q=float(np.quantile(maxz,.95))
    out={}
    for k,x,e,good in zip(names,val,se,ok,strict=True):
        h=float(q*e) if good else None
        ci=[float(x-h),float(x+h)] if good else None
        sign='undefined' if not good else 'positive' if ci[0]>0 else 'negative' if ci[1]<0 else 'unresolved'
        out[k]=dict(pp=float(x),se=float(e),joint=ci,direction=sign)
    return dict(family=len(names),critical=q,items=out)



def groups(x):
    # Raw order: seed, trial, task, lane. Return bank, task, trial x lane.
    return x.reshape(len(x),8,5,512).transpose(0,2,1,3).reshape(len(x),5,4096)


def summary(y):
    assert y.shape[1:]==(5,4096) and y.shape[0] in (2,5)
    assert y.dtype.kind in 'iu' and np.isin(y,[0,1,2]).all()
    return dict(counts=np.bincount(y.ravel(),minlength=3).tolist(),
                by_task=[np.bincount(v.ravel(),minlength=3).tolist() for v in y.transpose(1,0,2)],
                by_bank=[np.bincount(v.ravel(),minlength=3).tolist() for v in y])


def matrix(before,after):
    k=3*before.astype(np.int32)+after
    return np.bincount(k.ravel(),minlength=9).reshape(3,3).tolist()


def diff(before,after):
    m=matrix(before,after)
    rows=[matrix(x,y) for x,y in zip(before.transpose(1,0,2),after.transpose(1,0,2))]
    assert np.array_equal(np.sum(rows,axis=0),m)
    saved=m[1][0]+m[2][0]
    lost=m[0][1]+m[0][2]
    return dict(matrix=m,by_task=rows,saved=saved,lost=lost,net=saved-lost)


def hold(name,data,slots,reps=5000):
    assert name in ('confirm','test') and set(data)==set(CODES)
    assert slots.shape==((2 if name=='confirm' else 5),5,4096)
    assert slots.min()>=0 and slots.max()<8192
    for bank in slots:
        assert sum(len(np.unique(v)) for v in bank)==len(np.unique(bank))
    distinct=sum(len(np.unique(x)) for x in slots)
    if name=='test':
        assert distinct==37530
    totals={k:summary(v) for k,v in data.items()}
    values={}
    paired={}
    for a,b in PAIRS:
        k=a+'_'+b
        x,y=data[a],data[b]
        assert x.shape==y.shape==slots.shape
        paired[k]=diff(y,x)
        for j,label in enumerate(LABELS):
            delta=values[name+'_'+k+'_'+label]=(x==j).astype(np.int8)-(y==j)
            assert int(delta.sum())==totals[a]['counts'][j]-totals[b]['counts'][j]
            if j==0:
                assert delta.sum()==paired[k]['net']
    obs=np.stack(list(values.values()),axis=-1)
    assert np.all(obs[...,:3]==obs[...,3:6]-obs[...,6:])
    assert np.all(obs.reshape(-1,3).sum(axis=1)==0)
    seed=SEED+(name=='test')
    sims=draw_by_task(obs,slots,reps,seed).mean(0)
    xy=dict(zip(values,obs.mean((0,1,2))*100.,strict=True))
    return dict(seed=seed,trials=int(slots.size),distinct=distinct,groups=totals,paired=paired),xy,dict(zip(values,sims.T,strict=True))


def combined(parts,reps=5000):
    points,draws,results={},{},{}
    for name in ('confirm','test'):
        row,x,d=hold(name,*parts[name],reps)
        results[name]=row
        points.update(x)
        draws.update(d)
    assert len(points)==18
    return dict(**results,draws=reps,stats=intervals(points,draws,tuple(points)))


def reach(before,after,old_hit,used):
    # These are descriptive subsets of realized paths, not effects of the first switch.
    assert before.shape==after.shape==old_hit.shape==used.shape
    assert old_hit.dtype==used.dtype==np.bool_
    cross=2*old_hit.astype(np.int8)+used
    cells=[matrix(before[cross==j],after[cross==j]) for j in range(4)]
    assert np.array_equal(np.sum(cells,axis=0),matrix(before,after))
    return dict(cross=cells,old_flagged=int(old_hit.sum()),route_used=int(used.sum()),
                old_fail_flagged=int((old_hit&(before!=0)).sum()),old_fail_unflagged=int((~old_hit&(before!=0)).sum()),
                route_lost_no_switch=int(((~used)&(before==0)&(after!=0)).sum()),
                route_saved_no_switch=int(((~used)&(before!=0)&(after==0)).sum()))
