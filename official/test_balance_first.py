"""Exact row permutations; check finite population and paired decomposition."""
import itertools
import numpy as np
from balance_first import levels,intervals


def exhaustive():
    rng=np.random.default_rng(12)
    for n in (4,8,12):
        x=rng.normal(size=(2,n,3))
        b=[x[:,t].mean(1) for t in itertools.combinations(range(n),n//4)]
        g=np.asarray(b)
        mu=x.mean(1)
        np.testing.assert_allclose(g.mean(0),mu,atol=1.e-12)
        base=((x-mu[:,None])**2).sum(2).mean(1)
        actual=((g-mu)**2).sum(2).mean(0)
        np.testing.assert_allclose(actual,3*base/(n-1))
        two=(g[:,None,0]+g[None,:,1])*.5
        np.testing.assert_allclose(two.var((0,1)).sum(),3*base.sum()/(n-1)/4.)


def check():
    rng=np.random.default_rng(19)
    x=rng.uniform(.8,1.2,(32,2,3))
    x[:,1]+=x[:,0]
    x[:,0,2]*=.35
    z=np.concatenate((x.mean(0,keepdims=True),(x.sum(0)-x)/31))
    rows=levels(z)
    for i in (0,1):
        letter='CR'[i]+'_'
        r=z[:,1,2]-z[:,0,2]
        np.testing.assert_allclose((1-rows[letter+'need']/100)*r+z[:,0,2],z[:,1,i]/2)
        np.testing.assert_allclose((1-rows[letter+'zero']/100)*z[:,1,i],r)
    c,t=intervals(rows,1000)
    assert len(t)==13 and 1.5<c<4


if __name__=='__main__':
    exhaustive()
    check()
    print('paired finite-population and inversion tests passed')
