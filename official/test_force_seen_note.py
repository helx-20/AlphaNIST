"""Enumerate the feasible pairs of contact and other failures."""
from itertools import combinations,product
import numpy as np
from force_seen_note import components


def feasible(w,k,t):
    total=sum(w)
    pairs=np.asarray([(sum(p),total-sum(p)) for p in combinations(w,k)])
    return np.array([total+t,total,pairs[:,0].min(),pairs[:,0].max()]),pairs


def test_components():
    rng=np.random.default_rng(10522)
    cases=0
    for i,j in product(range(1,7),repeat=2):
        x,y=rng.random(i),rng.random(j)
        for k,l in product(range(i+1),range(j+1)):
            a,s=feasible(x,k,4.)
            b,t=feasible(y,l,2.)
            e=components(a,b)
            d=(t[:,None,:]-s[None,:,:]).reshape(-1,2)
            u=d.min(0)
            v=d.max(0)
            np.testing.assert_allclose(e,[u[0],v[0],u[1],v[1],-2.,sum(y)-sum(x)-2.],atol=1e-10)
            np.testing.assert_allclose(d.sum(1),e[-1]-e[-2],atol=1e-10)
            np.testing.assert_allclose(d[d[:,0].argmin(),1],v[1],atol=1e-10)
            np.testing.assert_allclose(d[d[:,0].argmax(),1],u[1],atol=1e-10)
            cases+=1
    print(cases,'shared-label comparisons passed')


if __name__=='__main__':
    test_components()
