import numpy as np
from boost_shift import buckets,terms


def test():
    a=np.array([[1,2,1,1,1],[2,1,1,1,1],[3,2,1,2,1],[4,2,1,1,1]])
    assert list(k.sum() for k in buckets(a).values())==[1,1,1,0,2]
    rng=np.random.default_rng(18)
    for rep in range(300):
        c=rng.integers(1,17,(2,100))
        risk=rng.random(100)
        if rep%2==0:
            c[1]=c[0,::-1]
        else:
            risk[:]=1
        r=c*risk
        q=.5*(c/c.sum(1,keepdims=True)+r/r.sum(1,keepdims=True))
        u,v=terms(c,risk,q)
        np.testing.assert_allclose(u+v,q[1]-q[0],atol=1e-15)
        if rep%2:
            np.testing.assert_allclose(v,0,atol=1e-15)
        else:
            assert (u[c[1]==c[0]]==0).all()
    print('300 marginal and normalization checks passed')


if __name__=='__main__':
    test()
