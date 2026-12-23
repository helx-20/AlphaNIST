"""Unequal durations, task masses, broken reset provenance and split period checks."""
import numpy as np
from uniform_budget import lengths, match, moments, rates


def reject(f,*args):
    try:
        f(*args)
    except AssertionError:
        return
    raise RuntimeError('unexpectedly accepted malformed data')


def test():
    # Both initial lanes appear in reverse order. One reset exactly at the last tick.
    at=np.array([1,0,2,7,700,701,702])
    fail=np.array([0,5,698])
    which=np.array([1,0,2])
    np.testing.assert_array_equal(lengths(at,fail,which,2,351),[3,1,349,347,1,0,0])
    reject(lengths,at,fail+[0,1,0],which,2,351)
    reject(lengths,at,fail,which,2,701)
    reject(lengths,at,fail,np.array([1,0,6]),2,351)
    reject(lengths,np.sort(np.r_[at,2]),fail,which,2,351)
    reject(lengths,np.array([0,351]),np.array([0]),np.array([0]),1,351)
    np.testing.assert_array_equal(lengths(np.array([0,350]),np.array([349]),np.array([0]),1,350),[350,0])
    p=np.array([.6,.4])
    q=np.array([.8,.2])
    u=np.array([.5,.5])
    # One safety failure and one timeout. Each slot occurs twice.
    h=np.array([[2,2],[1,0],[0,1]])
    duration=np.array([20,400])
    flat=moments(p,u,h,duration)
    target=moments(p,q,h,duration)
    assert np.array_equal(match(flat,420),flat)
    np.testing.assert_allclose(target,[4.,1.6,.4,192.,2.,2.5,344.,658.])
    z=match(target,420)
    a=rates(z)
    np.testing.assert_allclose(a['per_10k'],np.array([2.,1.6,.4,1.6])*10000/192)
    np.testing.assert_allclose(a['per_10k_draws'],[5000,4000,1000,4000])
    np.testing.assert_allclose([a['step_ess'],a['length']],[344**2/(658*192),48])
    # Allocating the same number of steps to each period differs from pooling births.
    assert rates(z+flat)['per_10k'][0]>rates(target+flat)['per_10k'][0]
    blank=np.zeros_like(h)
    assert not match(moments(p,q,blank,np.zeros(2)),0).any()
    assert rates(moments(p,q,np.array([[2,2],[0,0],[0,0]]),duration))['per_10k']==[0.]*4
    reject(moments,p,q,h,np.array([19,701]))
    reject(moments,p,q,h+[[0,0],[2,0],[0,0]],duration)
    reject(match,target,0)
    reject(match,np.zeros(8),420)
    rng=np.random.default_rng(219)
    for k in (3,10,100):
        p=rng.dirichlet(np.ones(k))
        q=rng.dirichlet(np.ones(k))
        slot=rng.integers(k,size=2000)
        length=rng.integers(1,351,size=len(slot))
        f=rng.choice(3,size=len(slot))
        h=np.array([np.bincount(x,minlength=k) for x in (slot,slot[f==1],slot[f==2])])
        t=np.bincount(slot,weights=length,minlength=k)
        a=q[slot]*k
        w=p[slot]/q[slot]
        truth=[a.sum(),a[f==1].sum(),a[f==2].sum(),a@length]
        for x in [(f>0),length]:
            truth.extend([(a*w)@x,(a*w*w)@x])
        np.testing.assert_allclose(moments(p,q,h,t),truth)
        assert rates(match(moments(p,q,h,t),length.sum()))['step_ess']<=1


if __name__=='__main__':
    test()
    print('uniform cost checks passed')
