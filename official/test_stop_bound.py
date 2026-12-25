"""Exhaustive product test with equal slopes, simultaneous changes and signed residuals."""
from itertools import product
import numpy as np
from stop_bound import optimistic


def brute(p,q,n,s,r):
    idx=np.arange(len(r))
    each=np.array(list(product(range(4),repeat=len(idx))),dtype=int)
    return np.min((p-s[idx,each].sum(1)/n)*(q+r[idx,each].sum(1)/n))


def run():
    rng=np.random.default_rng(80012)
    for h in range(300):
        m=h%6+1
        s=np.c_[np.zeros(m),np.sort(rng.integers(0,8,(m,3)),axis=1)]
        r=np.c_[np.zeros(m),rng.integers(-5,20,(m,3))]
        p,q,n=8.+rng.integers(6),6.+rng.integers(6),m+1
        if h%5==0:
            s*=.5
            r*=rng.uniform(.2,1.,s.shape)
        if h%7==0:
            r=s*(h%5)
        if h%11==0:
            s[:]=s[0]
            r[:]=r[0]
        obj=optimistic(p,q,n,s,r)
        np.testing.assert_allclose(obj['cost'],brute(p,q,n,s,r),rtol=1.e-13)
        assert sum(obj['counts'])==m
    s=np.array([[0,1,2,3],[0,2,3,5]])
    for q,j in [(1.,0),(100.,3)]:
        r=3*s
        out=optimistic(6,q,3,s,r)
        assert out['switches']==1 and out['counts'][j]==2
    assert optimistic(6,1,3,s,s*0)['counts'][-1]==2
    for p,q,r in [(1,200,s),(10,1,-s)]:
        try:
            optimistic(p,q,1,s,r)
        except AssertionError:
            continue
        raise AssertionError('non-positive factor accepted')
    print('Adaptive release upper bound: 300 exhaustive checks, simultaneous events and both endpoints OK')


if __name__=='__main__':
    run()
