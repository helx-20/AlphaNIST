"""Choose unmodified complete columns before an independent minibatch shuffle."""
import numpy as np


def scatter(total_square,square_mean,n):
    """Trace of the variance of a uniform quarter, given this card's data."""
    assert n>=4 and n%4==0 and square_mean>=0 and total_square>=0
    residual=total_square-n*square_mean
    assert residual>=-1e-10*(1+total_square)
    return 3*max(residual,0.)/(n*(n-1))


def terms(z,power,t):
    """Return centered projected column means and the linear coefficients of Q."""
    assert z.ndim==2 and z.shape[0]%4==0 and t>=1
    n=z.shape[0]//4*t
    assert n>=4 and n%4==0
    assert power.shape==(len(z),) and np.isfinite(power).all() and np.isfinite(z).all()
    center=z.mean(0,dtype=np.float64)
    h=power-2*t*(z@center)+t*(center@center)
    assert np.all(h>=-1.e-5*(1+power))
    v=z-center
    return v,(1-3/(n-1)),h*(3*n/((n-1)*t*t))


def control(aux,t):
    # Each summed statistic is in units of the allowed absolute difference in the mean.
    assert aux.shape[1]==8 and len(aux)%4==0 and np.isfinite(aux).all()
    a=aux.astype(np.float64,copy=True)
    assert np.all(a[:,0]>0) and np.all(a[:,3:]>=0) and np.all(a[:,3:].sum(1)==t)
    mu=a[:,1].mean()/t
    a[:,2]+=t*mu**2-2*mu*a[:,1]
    m=a.mean(0)/t
    assert m[2]>0
    a-=a.mean(0)
    limit=np.r_[.005*m[0],.005*np.sqrt(m[2]),.01*m[2],np.full(5,.0025)]
    return a/(limit*(len(a)//4*t))


def strata_split(active,fail,rng):
    pairs=[]
    for f in np.unique(fail):
        inside=active&(fail==f)
        outside=(~active)&(fail==f)
        a=rng.permutation(np.flatnonzero(inside))
        b=rng.permutation(np.flatnonzero(outside))
        k=min(len(a),len(b))
        if k:
            pairs.append(np.stack((a[:k],b[:k]),1))
    return np.concatenate(pairs,0) if pairs else np.empty((0,2),np.int64)


def choose(z,power,t,aux,fail,starts,seed):
    assert starts.shape==(4,len(z)//4) and np.array_equal(np.sort(starts.ravel()),np.arange(len(z)))
    assert fail.shape==(len(z),) and fail.dtype.kind in 'iu' and np.all((fail>=0)&(fail<=t))
    v,scale,price=terms(z,power,t)
    w=control(aux,t)
    assert len(w)==len(v)
    rng=np.random.default_rng(seed)
    picks=[]
    summaries=[]
    for start in starts:
        active=np.zeros(len(v),bool)
        active[start]=True
        delta=v[start].sum(0)
        ctrl=w[start].sum(0)
        bound=np.maximum(1.,np.abs(ctrl))
        first=scale*(delta@delta)+price[start].sum()
        assert first>0
        swaps=0
        for _ in range(4):
            pair=strata_split(active,fail,rng)
            gain=price[pair[:,0]]-price[pair[:,1]]
            for k in np.argsort(-gain,kind='stable'):
                a,b=pair[k]
                c=ctrl+(w[b]-w[a])
                if np.any(np.abs(c)>bound+1e-10):
                    continue
                d=v[b]-v[a]
                if scale*(2*(d@delta)+(d@d))<gain[k]:
                    active[a]=False
                    active[b]=True
                    ctrl=c
                    delta+=d
                    swaps+=1
        take=rng.permutation(np.flatnonzero(active))
        assert len(take)==len(start) and np.array_equal(np.sort(fail[take]),np.sort(fail[start]))
        np.testing.assert_allclose(delta,v[take].sum(0),rtol=1.e-8,atol=1.e-7)
        np.testing.assert_allclose(ctrl,w[take].sum(0),rtol=1.e-8,atol=1.e-8)
        assert (np.abs(ctrl)<=bound+1.e-8).all()
        last=scale*(delta@delta)+price[take].sum()
        assert 0<=last<=first*(1+1.e-10)
        summaries.append(dict(swaps=swaps,original=float(first),final=float(last),
                              allowed=bound.tolist(),observed=ctrl.tolist(),
                              original_energy=float(power[start].sum()),final_energy=float(power[take].sum()),
                              replaced=int((~active[start]).sum())))
        picks.append(take)
    picks=np.stack(picks)
    visits=np.bincount(picks.ravel(),minlength=len(v))
    assert visits.sum()==len(v) and visits.max()<=4
    return picks,dict(groups=summaries,multiplicity=np.bincount(visits,minlength=5).tolist())
