"""Independent local permutations, reused for five epochs. No simulator dependencies."""
import numpy as np


def group_variance(n,squared,mean2,groups=4):
    # 'squared' is the sum of squared norms of *already weighted* per-row gradients.
    assert type(n) is int and type(groups) is int and n%groups==0 and n>=groups>=2
    assert np.isfinite([squared,mean2]).all() and min(squared,mean2)>=0.
    x=squared/n-mean2
    assert x>=-1.e-10*max(1.,mean2)
    return max(0.,x)*(groups-1)/(n-1)


def world(local):
    a=np.asarray(local,dtype=float)
    assert a.ndim==1 and a.size>=1 and np.isfinite(a).all() and a.min()>=0.
    return float(a.sum()/a.size**2)


def coefficient(a):
    z=np.asarray(a,dtype=float)
    assert z.ndim==1 and len(z)>1 and np.isfinite(z).all()
    return float(len(z)/(len(z)-1)*np.square(z-z.mean()).sum())


def momentum(beta=.9,k=4,q=5):
    assert 0.<=beta<1. and k>1 and q>0
    s=np.arange(k*q).reshape(q,k)
    a=(1.-beta)*(beta**(k*q-1-s)).sum(0)
    b=(1.-beta**(k*q-s)).sum(0)
    np.testing.assert_allclose(a.sum(),1.-beta**(k*q),atol=1.e-14)
    return dict(last=a.tolist(),sum=b.tolist(),end=coefficient(a),cumulative=coefficient(b/b.sum()))
