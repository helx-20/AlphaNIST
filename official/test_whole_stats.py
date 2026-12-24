"""Check Gram estimates against actual vectors, including empirical centering."""
import numpy as np
from itertools import product
from whole_stats import ARMS,COLUMNS,PAIRS,compare,evaluate,raw_trace,analyze


def matrix(x):
    g=x.reshape(2,-1,x.shape[-1])
    return (g@g.transpose(0,2,1)).reshape(2,*x.shape[1:3],*x.shape[1:3])


def test_centers():
    rng=np.random.default_rng(6111)
    for n in (2,3,4):
        x=rng.normal(size=(2,n,8))
        x[0]*=4.
        # Use all ordered resamples, in opposite orders for the two strata.
        w=np.array([np.bincount(t,minlength=n) for t in product(range(n),repeat=n)])
        w=np.stack((w,w[::-1]))
        w=np.concatenate((np.ones((2,1,n),int),w),axis=1)
        rows,pop=evaluate(x@x.transpose(0,2,1),w)
        direct=[]
        for i in range(w.shape[1]):
            paired=[]
            for j in range(2):
                v=np.repeat(x[j],w[j,i],axis=0)
                u=np.mean([s@t for a,s in enumerate(v) for b,t in enumerate(v) if a!=b])
                paired.append([v.var(0,ddof=1).sum(),u])
            direct.append(np.mean(paired,0))
        np.testing.assert_allclose(rows,direct,atol=1.e-10)
        np.testing.assert_allclose(rows[1:].mean(0),pop,atol=1.e-10)


def test_metric():
    rng=np.random.default_rng(7661)
    x=rng.normal(size=(2,4,8,37))
    x[0,:,0]*=7.
    x[1,2]*=3.
    x[:,3]=x[:,1]*.3+x[:,3]*.1
    g=matrix(x)
    w=np.ones((2,3,8))
    w[:,2,0]=0
    w[:,2,1]=2
    for (m,b),(tag,point,diff,r) in zip(PAIRS,compare(g,w),strict=True):
        assert tag==m+'_minus_'+b
        a,c=(x[:,COLUMNS.index(s)] for s in (b,m))
        def var(y,ddof=1):
            return y.var(1,ddof=ddof).sum(1).mean()
        direct=(var(c)-var(a))/var(a)
        u=np.mean([s@t for p in c-a for i,s in enumerate(p) for j,t in enumerate(p) if i!=j])
        np.testing.assert_allclose([direct,u/var(a),direct+u/var(a)],point)
        np.testing.assert_allclose(r['norm2'],u)
        center=(np.square((c-a).mean(1)).sum(1).mean())/var(a,0)
        np.testing.assert_allclose(diff[0]+[direct,center,direct+center],point,atol=1.e-10)
    z=x[:,:3]
    t,f,h=(z[:,i] for i in range(3))
    obs=raw_trace(matrix(z))
    np.testing.assert_allclose([var(f)/var(t),var(t-f)/var(t),var(t-.5*h)/var(t)-1],
                               [obs['first'],obs['rest'],obs['raw_change']],atol=1.e-10)
    np.testing.assert_allclose((var(f-.5*h)-var(f))/var(t),obs['first_change'],atol=1.e-10)
    out=analyze({m:g for m in ARMS},{m:matrix(z) for m in ARMS},500)
    assert out['family']==45 and len(out['arms'])==3
    est=out['arms']['head']['pairs']['updated_minus_original']['metrics']
    assert est['variance']['value']<0
    np.testing.assert_allclose(np.diff(est['shift']['joint']),2*out['multiplier']*est['shift']['se'])


if __name__=='__main__':
    test_centers()
    test_metric()
    print('all ordered resamples through n=4, within-card U centers, 45 contrasts and covariance checks ok')
