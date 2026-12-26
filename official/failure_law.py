"""Fixed-target proposal design. Selection is confined to one training block."""
import numpy as np
from scipy.optimize import minimize
from moment_law import solve, strata

AXES=('failure','raw','adam')
CANDIDATES=('failure','joint')
LIMIT=.02


def partition(original,base,task):
    """Consecutive complete deciles per task. Never use outcomes to set a cut."""
    n=len(base)
    assert original.shape==base.shape==task.shape==(n,) and task.dtype.kind in 'iu'
    assert np.array_equal(np.unique(task),np.arange(5))
    assert abs(base.sum()-1.)<1.e-11 and min(base)>=.5/n
    bins,size,_=strata(original)
    assert len(size)==10
    group=np.full(n,-1,dtype=np.int64)
    labels=[]
    for t in range(5):
        u=task==t
        sums=np.bincount(bins[u],weights=base[u],minlength=len(size))
        cuts=[]
        left=0
        for j in range(len(size)):
            if sums[left:j+1].sum()>=LIMIT:
                cuts.append((left,j))
                left=j+1
        assert cuts
        cuts[-1]=(cuts[-1][0],len(size)-1)
        for lo,hi in cuts:
            ok=u&(bins>=lo)&(bins<=hi)
            assert (group[ok]==-1).all()
            group[ok]=len(labels)
            labels.append((t,lo,hi))
    assert group.min()==0 and group.max()==len(labels)-1
    r=np.bincount(group,weights=base)
    # Use one consistent normalization for the two solvers and the feasibility proof.
    assert abs(r.sum()-1.)<1.e-11 and r.min()>=LIMIT-1.e-13
    r=r/r.sum()
    lower=np.zeros_like(r)
    np.maximum.at(lower,group,.5/n/base)
    lower*=r
    assert (lower>0.).all() and (lower<=r).all() and lower.sum()<1.
    return group,r,lower,np.array(labels)


def value(a,b,s):
    return (a@s)*(b@(1./s))


def bound(a,b,lower,s,weights):
    """Global lower bound for a weighted sum, via a tangent over floor-simplex vertices."""
    assert b.shape==(len(weights),len(a)) and np.min(b)>0.
    assert (weights>=0.).all() and abs(weights.sum()-1.)<1.e-12
    x=s/(a@s)
    c=weights@b
    g=-c/(x*x)
    rem=1.-lower.sum()
    slope=(g@lower+rem*g)/(a@lower+rem*a)
    f=c@(1./x)
    return float(f-g@x+slope.min())


def optimize(a,b,r,lower):
    """Minimize the worst normalized cost. The dual gradient is the vector of costs."""
    assert np.isfinite([*a,*b.flat,*r,*lower]).all()
    assert b.shape==(3,len(a)) and a.shape==r.shape==lower.shape
    assert min(a)>0. and b.min()>0. and min(lower)>0.
    assert abs(r.sum()-1.)<1.e-11 and (r>=lower).all() and lower.sum()<1.
    unit=b/value(a,b,r)[:,None]
    np.testing.assert_allclose(value(a,unit,r),1.,atol=1.e-12,rtol=0.)

    def primal(w):
        assert w.sum()>.9 and np.min(w)>=-1.e-8
        v=np.maximum(w,0.)
        v/=v.sum()
        s,_=solve(a,v@unit,lower)
        return s,value(a,unit,s)

    def dual(w):
        _,scores=primal(w)
        return -float(w@scores),-scores

    def certify(w,single=False):
        w=np.maximum(w,0.)
        w/=w.sum()
        s,v=primal(w)
        lb=bound(a,unit,lower,s,w)
        cost=float(v[0] if single else max(v))
        gap=cost-lb
        assert -1.e-10<gap<1.e-7 and cost<=1.+1.e-7
        assert abs(s.sum()-1.)<1.e-12 and (s>=lower).all()
        return dict(mass=s.tolist(),ratios=v.tolist(),dual=w.tolist(),
                    cost=cost,lower_bound=lb,gap=gap,active=np.flatnonzero(s==lower).tolist())

    res=minimize(dual,np.ones(3)/3.,jac=True,method='SLSQP',
                 bounds=[(0.,1.)]*3,
                 constraints=[dict(type='eq',fun=lambda x:x.sum()-1.,jac=lambda x:np.ones_like(x))],
                 options={'ftol':1.e-14,'maxiter':150})
    w=np.maximum(res.x,0.)
    w/=w.sum()
    # Polish on the active face. The certificate, not a solver status, decides accuracy.
    for _ in range(50):
        _,scores=primal(w)
        hi=np.argmax(scores)
        lo=np.argmin(np.where(w>1.e-13,scores,np.inf))
        if scores[hi]-w@scores<=3.e-9:
            break
        move=np.eye(3)[hi]-np.eye(3)[lo]
        left,right=0.,w[lo]
        if move@primal(w+right*move)[1]<0.:
            for _ in range(33):
                q=(left+right)/2.
                if move@primal(w+q*move)[1]>0.:
                    left=q
                else:
                    right=q
        w+=right*move
    return dict(failure=certify(np.array([1.,0.,0.]),True),joint=certify(w))


def fit(a,b,r,lower,task):
    assert task.shape==r.shape and task.dtype.kind in 'iu'
    c=b.copy()
    pooled=[]
    for t in np.unique(task):
        take=task==t
        for j,k in enumerate(AXES):
            if c[j,take].min()<=0.:
                # Contributions at r are b/r. Redistribute that total in proportion to r.
                total=(c[j,take]/r[take]).sum()
                if total<=0.:
                    raise ValueError('Nonpositive task total, no new proposal')
                c[j,take]=r[take]**2*total/r[take].sum()
                pooled.append((int(t),k))
    np.testing.assert_allclose(value(a,c,r),value(a,b,r),rtol=1.e-12)
    return dict(pooled=pooled,fitted_moments=c.tolist(),solutions=optimize(a,c,r,lower))
