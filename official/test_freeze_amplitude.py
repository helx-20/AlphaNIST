"""Check weighted U statistics by enumeration, including repeated original indices."""
import itertools
import numpy as np
from freeze_amplitude import delta,summary,point,kernels


def test():
    rng=np.random.default_rng(345)
    x=rng.normal(size=(5,4))+[2.,4.,0.,3.]
    y=.75*x+rng.normal(size=x.shape)*.4
    a=x@x.T
    all_ids=np.array([p for p in itertools.product(range(5),repeat=5) if len(set(p))>1])
    samples=np.stack([np.bincount(t,minlength=5) for t in all_ids]).astype(float)
    m=np.vstack([np.ones(5),samples])
    r=delta(a,y@y.T,x@y.T,m)
    i,j=np.where(~np.eye(5,dtype=bool))
    for k,raw in enumerate(all_ids,1):
        valid=raw[i]!=raw[j]
        left=raw[i][valid]
        right=raw[j][valid]
        B,C,S=[(f[left]*g[right]).sum(1).mean() for f,g in [(x,x),(x,y),(y,y)]]
        v,w=[((z[left]-z[right])**2).sum(1).mean()*.5 for z in (x,y)]
        np.testing.assert_allclose([r[key][k] for key in ('B','C','S','V0','V','D')],
                                   [B,C,S,v,w,w*B**2-v*C**2],rtol=1.e-9,atol=1.e-9)
    q=point(r)
    oracle=r['D'][0]/(r['C'][0]**2*r['V0'][0])
    assert abs(oracle)>1.e-4
    np.testing.assert_allclose(oracle*100,q['variance_pct'],rtol=1.e-9,atol=1.e-10)
    z=.4*x
    equal=delta(a,z@z.T,x@z.T,m)
    q=point(equal)
    np.testing.assert_allclose([q['scale'],q['variance_pct'],q['orthogonal'],q['adjusted_error_pct']],
                               [.4,0,0,0],atol=1.e-9)
    np.testing.assert_allclose(equal['D'],0.,atol=1.e-9)
    reversed_case=delta(a,z@z.T,-x@z.T,m)
    assert point(reversed_case) is None
    assert summary(dict(negative=reversed_case))['negative']['scale_adjusted'] is None
    try:
        kernels(a,np.array([[0,0,0,0,5.]]))
    except ValueError:
        pass
    else:
        raise AssertionError('no distinct pair')
    print(len(all_ids),'ordered nondegenerate resamples, scalar and reversed controls passed')


if __name__=='__main__':
    test()
