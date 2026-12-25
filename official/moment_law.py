"""Minimum-cost risk strata for centered, importance-weighted per-start gradient moments."""
from hashlib import sha256
import numpy as np

NAMES=('current','uniform','flat','fitted','ordered')


def solve(a,b,lower):
    """Minimize (a @ x) * (b @ (1/x)) on the probability simplex with a positive floor."""
    a,b,l=(np.asarray(x,dtype=np.float64) for x in (a,b,lower))
    assert a.ndim==1 and a.shape==b.shape==l.shape and len(a)>0
    assert all(np.isfinite(x).all() and x.min()>0 for x in (a,b,l))
    free=1.-l.sum()
    assert free>0

    def given(lam):
        h=np.sqrt(b/(a+lam))
        # Bind every below-floor component, then distribute the remaining mass.
        active=np.zeros(len(a),dtype=bool)
        for _ in range(len(a)):
            alpha=(1.-l[active].sum())/h[~active].sum()
            x=alpha*h
            cut=x<l
            if np.array_equal(cut,active):
                p=np.maximum(l,x)
                return (a@p)-alpha**2*(b@(1./p)),p,alpha,active
            assert (cut|~active).all() and not cut.all()
            active=cut
        raise AssertionError('inconsistent floor set')

    lo=0.
    hi=(a@l)/free
    assert given(lo)[0]>=-1.e-11*a.max() and given(hi)[0]<=1.e-11*a.max()
    for _ in range(80):
        mid=(lo+hi)/2
        if given(mid)[0]>0:
            lo=mid
        else:
            hi=mid
    lam=(lo+hi)/2
    f,p,alpha,mask=given(lam)
    assert np.isclose(p.sum(),1.,rtol=0.,atol=2.e-13) and np.all(p>=l)
    c=a@p
    v=b@(1./p)
    assert abs(f)<1.e-10*c and abs(c/v-alpha**2)<1.e-10*c/v
    residual=(a+lam-alpha**2*b/p**2)/(a+lam)
    assert np.min(residual)>-1.e-10 and np.max(abs(residual[~mask]))<1.e-10
    # Dual multiplier identity follows by multiplying stationarity by p and summing.
    assert abs((p@(residual*(a+lam)))-lam)<1.e-10*c
    return p,dict(lam=float(lam),alpha=float(alpha),cost=float(c),moment=float(v),
                  objective=float(c*v),active=np.flatnonzero(mask).tolist())


def strata(q):
    assert q.ndim==1 and np.isfinite(q).all() and abs(q.sum()-1.)<1.e-11
    assert np.all(q>=.5/len(q))
    # Include all ties in the bin on the left. Empty bins are discarded.
    levels,inv,count=np.unique(q,return_inverse=True,return_counts=True)
    cuts=levels[np.searchsorted(np.cumsum(levels*count),np.arange(1,10)/10.)]
    _,idx=np.unique(np.searchsorted(cuts,q,side='left'),return_inverse=True)
    n=np.bincount(idx)
    mass=np.bincount(idx,weights=q)
    assert (n>0).all() and (mass>0).all() and len(n)<=10
    return idx,n,mass


def table(q,idx,n,mass,ordered=False):
    """Same bin totals, preserving the exploration floor even for the smallest slot."""
    floor=.5/len(q)
    extra=mass-floor*n
    assert np.isfinite(mass).all() and np.min(extra)>=-1.e-12
    rem=np.maximum(extra,0.)
    h=q-floor if ordered else np.ones_like(q)
    sums=np.bincount(idx,weights=h)
    prob=np.divide(h,sums[idx],out=1./n[idx],where=sums[idx]>0)
    new=floor+prob*rem[idx]
    assert np.all(new>=floor) and abs(new.sum()-1.)<2.e-11
    np.testing.assert_allclose(np.bincount(idx,weights=new),mass,atol=1.e-11,rtol=0.)
    return new


def propose(q,slot,steps,v):
    assert q.ndim==1 and slot.shape==steps.shape==v.shape and slot.ndim==1
    assert np.isfinite(v).all() and np.all(steps>0) and slot.min()>=0 and slot.max()<len(q)
    idx,n,cur=strata(q)
    group=idx[slot]
    z=n[group]*q[slot]
    a=np.bincount(group,weights=steps/z,minlength=len(n))/len(slot)
    b=np.bincount(group,weights=v*z,minlength=len(n))/len(slot)
    l=.5*n/len(q)
    best,cert=solve(a,b,l)
    cols=[q,np.full_like(q,1./len(q)),table(q,idx,n,cur),table(q,idx,n,best),table(q,idx,n,best,True)]
    x=np.column_stack(cols)
    assert np.min(x)>=.5/len(q) and np.allclose(x.sum(0),1.,atol=2.e-10,rtol=0.)
    grid=np.bincount(group,minlength=len(n))
    assert (grid>0).all()
    pred=np.array([a@best,b@(1./best)])
    u=x[slot,3]/q[slot]
    np.testing.assert_allclose(pred,[np.mean(steps*u),np.mean(v/u)],rtol=1.e-11)
    bins=[]
    for j in range(len(n)):
        mask=idx==j
        level=q[mask]*len(q)
        bins.append(dict(size=int(n[j]),train=int(grid[j]),low=float(level.min()),high=float(level.max()),
                         floor=float(l[j]),old=float(cur[j]),new=float(best[j]),A=float(a[j]),B=float(b[j])))
    return idx,x,dict(bins=bins,solution=cert)


def weighted_quantiles(h,q):
    ix=np.argsort(h,kind='stable')
    return h[ix[np.searchsorted(np.cumsum(q[ix]),[.01,.1,.5,.9,.99])]].tolist()


def inventory(x,p,task):
    assert p.shape==task.shape==(len(x),) and x.shape[1]==len(NAMES)
    assert p.min()>0 and np.all(x>=.5/len(x))
    assert set(np.unique(task))==set(range(5))
    report={}
    for name,row in zip(NAMES,x.T,strict=True):
        w=p/row
        assert np.allclose(np.bincount(task,weights=row*w),.2,rtol=0,atol=1.e-11)
        ratio=row/x[:,0]
        assert np.isclose(q0:=x[:,0]@ratio,1.,rtol=0,atol=1.e-11)
        scale=ratio**-2
        report[name]=dict(sha=sha256(row.astype('<f8').tobytes()).hexdigest(),
                          mass=float(q0),max_weight=float(w.max()),minimum=float(row.min()*len(p)),
                          tasks=np.bincount(task,weights=row).tolist(),
                          tv=float(np.abs(row-x[:,0]).sum()/2),priority=weighted_quantiles(scale,x[:,0]),
                          doubled=float(x[scale>=2,0].sum()),halved=float(x[scale<=.5,0].sum()))
    return report
