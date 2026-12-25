"""Independent direction, simplex enumeration, scalar checks and corrupted receipts."""
from copy import deepcopy
import numpy as np
from fork_mixture import lower,fit,solution,normalize
from fork_mixture_stats import freeze,estimate,intervals,PAIRS


def reject(fn,*a):
    try:
        fn(*a)
    except (AssertionError,ArithmeticError,ValueError):
        return
    raise RuntimeError("accepted invalid data")


def test():
    rng=np.random.default_rng(762414)
    for n in (2,3,5):
        for j in range(48):
            c,b=np.exp(rng.normal(0,1.2,(2,n)))
            m=rng.dirichlet(np.ones(n)*2.)
            f=rng.uniform(.1,1.,n)
            if j%4==0:
                f[:]=1.-rng.uniform(1.e-8,1.e-6,n)
            if j%4==1:
                f[:-1]=1.
            a=solution(c,b,m,f)
            assert np.all(a>=f) and abs(a@m-1)<1.e-12
            value=lambda x:(x@c)*((1./x)@b)
            assert lower(c,b)<=value(a)*(1.+2.e-11)
            free=1.-m@f
            if n==2:
                t=np.linspace(0.,1.,4001)
                simplex=np.stack([t,1-t],1)
            elif n==3:
                u=np.indices((51,51)).reshape(2,-1).T
                u=u[u.sum(1)<=50]/50.
                simplex=np.column_stack([u,1.-u.sum(1)])
            else:
                simplex=rng.dirichlet(np.ones(n)*.4,size=2000)
            assert value(a)<=value(f+free*simplex/m).min()*(1.+2.e-12)
            # All feasible one-sided transfers of mass have non-negative derivative.
            grad=(c*((1./a)@b)-(a@c)*b/a**2)/m
            for i in np.flatnonzero(a>f+1.e-10):
                assert grad[i]<=grad.min()+1.e-8*value(a)
            s=solution(8*c,.1*b,m,f)
            np.testing.assert_allclose(a,s,atol=2.e-12,rtol=2.e-12)
            x=solution(c,b,m,np.full(n,1.e-8))
            np.testing.assert_allclose(value(x),lower(c,b),rtol=1.e-11)
            t=normalize(c,m,f)
            free_idx=t>f
            assert free_idx.any()
            np.testing.assert_allclose((t/c)[free_idx],(t/c)[free_idx][0])
    # Raw optimum before splitting and factor coincide only in the stated special case.
    m=np.array([.45,.55])
    f=np.full(2,.1)
    c=np.array([1.,1.5])
    d=np.array([.03,.17])
    g=np.array([.05,.2])
    r=fit(c,2*c,d,g,m,f)
    np.testing.assert_allclose(r['both'],r['factor'],rtol=1.e-12)
    np.testing.assert_allclose(r['plain'],1.)
    v=c**2
    r=fit(c,v,d,g,m,f)
    assert np.max(abs(r['both']-r['factor']))>.01
    np.testing.assert_allclose((c+d)*r['duration']/((c+d)@r['duration']),c/c.sum())
    for val in (np.array([0.,1.]),np.array([1.,np.inf]),np.array([1.,np.nan])):
        reject(solution,c,val,m,f)
    reject(solution,c,v,m,np.ones(2))
    reject(solution,c,v,2*m,f)
    agg=rng.uniform(.8,1.2,size=(99,5,21))
    agg[:,:,0]=rng.integers(20,40,size=(99,5))
    agg[:,:,4]=rng.integers(80,120,size=(99,5))
    agg[:,:,1]*=1000
    agg[:,:,2:4]*=200
    agg[:,:,18]*=200
    agg[:,:,19:]*=50
    tab=freeze(agg[:96],dict(mass=[.2]*5,minimum=[.6]*5))
    y=agg[96:]
    values,diag=estimate(y,tab)
    def scalar(row,mode):
        n=sum(row[:,0])
        m=sum(row[:,4])
        a=tab['a'][diag[mode]['mode']]
        use=diag[mode]['split']
        t=sum(w*(k[1]/n+use*k[18]/m) for k,w in zip(row,a,strict=True))
        return t*np.array([sum((k[2+i]/n-use*k[19+i]/m)/w for k,w in zip(row,a,strict=True))
                           for i in range(2)])
    for i,row in enumerate(y):
        for j,(l,r) in enumerate(PAIRS):
            expected=(scalar(row,l)-scalar(row,r))/scalar(row,'n')
            np.testing.assert_allclose(values[i,j],expected,atol=1.e-12)
    for k in ('plain','base','factor'):
        bad=deepcopy(tab)
        bad['a'][k][0]*=.5
        reject(estimate,y,bad)
    reject(freeze,agg[:97],{})
    t=rng.normal(size=(10001,3,6,2))
    t[0]=0.
    t[:,2,1,0]=0.
    s,usable,q=intervals(t)
    assert usable.sum()==35 and s[2,1,0]==0. and q>1.
    t[2,1,1,0]=np.inf
    reject(intervals,t)
    print("144 active-set, cost derivative, lower bound, clipped multiplier, held scalar and invalid tests OK")


if __name__=='__main__':
    test()
