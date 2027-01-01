"""Full enumeration of 40,320 possible slot assignments and 20 offsets on a tiny pool."""
from itertools import permutations
import numpy as np
from native_equal import N,R,PROFILE,CYCLE,moment,Q


def explicit(n,h):
    # Build each row's actual circular row incidence independently.
    c=np.repeat((2,3),n//2)
    q=np.repeat(np.arange(n),c).reshape(-1,20)
    h=np.array(h,dtype='float64')
    coeff=[]
    for shift in range(20):
        w=np.zeros(n)
        for i,k in enumerate(CYCLE):
            rows=q[:,(k+shift)%20]
            assert len(np.unique(rows))==n//8
            w[rows]+=20*h[i]/c[rows]
        coeff.append(w)
    return np.asarray(coeff)


def check(n=8):
    perm=np.array(list(permutations(range(n))),dtype=int)
    X=np.random.default_rng(243).normal(size=(n,3))+[1.,-2.,4.]
    mats=X[perm].reshape(-1,n,3)
    mu=X.mean(0)
    V=((X-mu)**2).sum()
    M=n*(mu@mu)
    base=7*V/(n*(n-1))
    for k,h in PROFILE.items():
        a,b,l,u=map(float,moment(n,h))
        w=explicit(n,h)
        assert np.allclose(w.mean(0),float(sum(h)))
        assert np.isclose(w.var(axis=1).mean(),a,rtol=1.e-12,atol=1.e-14)
        assert np.isclose(w.mean(axis=1).var(),b,rtol=1.e-12,atol=1.e-14)
        r=np.mean([np.square((row@mats)/n-float(sum(h))*mu).sum(1).mean() for row in w])
        assert abs((l+u*M/V)*base-r)<1.e-11
        for size in (16,40,184,2048):
            v=explicit(size,h)
            x,y=map(float,moment(size,h)[:2])
            assert np.isclose(v.var(axis=1).mean(),x,atol=1.e-15,rtol=1.e-12)
            assert np.isclose(v.mean(axis=1).var(),y,atol=1.e-15,rtol=1.e-12)
    a,b,l,u=moment(N,PROFILE["first1"])
    assert b==Q(8,3*N*N) and a+b==Q(22,3) and l+b/7==Q(22,21)
    assert moment(N,PROFILE["first20"])==(0,0,0,0)
    print("20 offsets x 40320 permutations x 5 profiles, 4 additional sizes and full-pool identity verified")


if __name__=="__main__":
    check()
