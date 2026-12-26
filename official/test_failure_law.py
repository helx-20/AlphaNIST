"""Verify primal optima independently, bounds and the full ten-bin catalog."""
import sys
import numpy as np
from failure_law import *
from slot_data import stamp


def brute():
    rng=np.random.default_rng(8126112)
    for j in range(6):
        n=3
        r=rng.dirichlet(np.full(n,4.))
        lower=r*rng.uniform(.1,.98,size=n)
        b=rng.uniform(.1,4.,size=(3,n))
        a=rng.uniform(1.,350.,size=n)
        if j==0:
            b[:]=b[0]
        if j==1:
            a[:]=1.
            b[:]=np.eye(3)+.2
            r[:]=1./3.
            lower[:]=.05
        y=optimize(a,b,r,lower)
        z=np.arange(301)
        i,k=np.where(z[:,None]+z[None,:]<=300)
        grid=np.stack([i,k,300-i-k])/300.
        s=lower[:,None]+grid*(1.-lower.sum())
        v=(a@s)*(b@(1./s))/value(a,b,r)[:,None]
        for key,vals in zip(CANDIDATES,[v[0],v.max(0)],strict=True):
            row=y[key]
            assert row['lower_bound']-1.e-9<=row['cost']<=vals.min()+1.e-8
            assert vals.min()-row['cost']<.002
            assert 0.<=row['gap']+1.e-10<1.e-7
        assert y['failure']['ratios'][0]<=y['joint']['ratios'][0]+1.e-8
    # A deliberately nonpositive cell may be pooled in fitting only.
    u=np.array([[2.,-1.e-6,7.],[1.,2.,4.],[4.,2.,3.]])
    q=u.copy()
    x=fit(a,u,r,lower,np.array([0,0,1]))
    assert x['pooled']==[(0,'failure')]
    np.testing.assert_array_equal(q,u)
    u[0,0]=0.
    try:fit(a,u,r,lower,np.array([0,0,1]))
    except ValueError:pass
    else:raise AssertionError('nonpositive task')
    print('Checked six primal/dual optima against 45,451 grid points each, active floors and pooling')


def catalog(path):
    archive=np.load(path,allow_pickle=False)
    p,q,b=(archive[k] for k in ('p','q','base'))
    assert stamp(b)=='f998fcd05aef7e97f452364a8e165e0658d07fb50530695f5ca4b71495cb7061'
    _,task=np.unique(p,return_inverse=True)
    g,r,l,labels=partition(q,b,task)
    assert np.array_equal(strata(q)[0],archive['bins'])
    assert (r>=.02-1.e-13).all()
    for j,(i,lo,hi) in enumerate(labels):
        np.testing.assert_array_equal(g==j,(task==i)&(archive['bins']>=lo)&(archive['bins']<=hi))
    for s in [r,l+(1.-l.sum())/len(l)]:
        proposal=b*s[g]/r[g]
        np.testing.assert_allclose(np.bincount(g,weights=proposal),s,atol=1.e-12)
        assert proposal.min()>=.5/len(p)-1.e-16
    print(len(l),'groups in the actual 262144-slot population, minimum',min(r),'floor sum',sum(l))


if __name__=='__main__':
    brute()
    if len(sys.argv)>1:
        catalog(sys.argv[1])
