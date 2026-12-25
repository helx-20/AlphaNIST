"""Exact finite expectation, reweighting direction, ragged totals and corrupt inputs."""
import numpy as np
from fixed_shift import contributions,summarize,estimates,analyze


def invalid(fn):
    try:
        fn()
    except AssertionError:
        return
    raise RuntimeError('corruption accepted')


def test():
    x=np.array([[.7,.5,.4,.6],[.3,.5,.6,.4]])
    i=np.arange(2)
    d=np.array([100,28])
    p=np.array([.55,.45])
    v=np.array([[33.,49.],[94.,16.]])
    a=(p/x[:,0])[:,None]**2*v
    z,u=contributions(x,i,d,a)
    avg=np.einsum('ijk,i->jk',z,x[:,0])
    np.testing.assert_allclose(avg[:,0],d@x)
    np.testing.assert_allclose(avg[:,1:],(p[:,None]**2/x).T@v)
    np.testing.assert_array_equal(u[:,0],1.)
    gen=np.random.default_rng(701)
    blk=np.repeat(np.arange(288),gen.integers(0,14,size=288))
    slot=gen.choice(2,p=x[:,0],size=len(blk))
    assert len(np.unique(blk))<288
    t,diag=summarize(x,slot,d[slot],a[slot],blk,288)
    np.testing.assert_allclose(t.sum(0)[1:].reshape(4,3),z[slot].mean(0)*len(slot))
    assert diag['current']['effective']==len(blk) and diag['ten']['effective']<len(blk)
    r=analyze(t)
    assert r['family']==8 and r['draws']==10000 and r['valid']
    v0,j,b=estimates(t.sum(0,keepdims=True))
    np.testing.assert_allclose(v0[0],z[slot].mean(0))
    for k,h in enumerate(['ten','slot'],2):
        for l,g in enumerate(['current','uniform']):
            for c,y in enumerate(['raw','adam']):
                item=r['rows'][h][g][y]
                assert item['relative']==j[0,k,c]/j[0,l,c]-1
                assert item['joint'][0]<item['relative']<item['joint'][1]
    import json
    assert json.loads(json.dumps(r,allow_nan=False))==r
    bad=x.copy()
    bad[0,2]=0.
    invalid(lambda:contributions(bad,i,d,a))
    invalid(lambda:contributions(x,i-1,d,a))
    invalid(lambda:contributions(x,i,d*0,a))
    invalid(lambda:contributions(x,i,d,a*np.nan))
    invalid(lambda:analyze(np.ones_like(t)))
    invalid(lambda:analyze(t[:287]))
    invalid(lambda:estimates(np.zeros((1,13))))
    print('Exact law, irregular birth counts, all eight ratios, invalid and degenerate cases OK')


if __name__=='__main__':
    test()
