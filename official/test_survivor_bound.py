"""Check random multiplier moments, all included boundary lengths and denominator conversion."""
import numpy as np
from survivor_bound import remaining,values,calculate,K,CLOCK


def test():
    v=np.linspace(.5,1.,1001)
    p=np.r_[v,1./np.sqrt(2.)]
    q=1/p-1
    mid=np.vstack([q*.5,1.-q,q*.5])
    for power in (0,1,2):
        exact=p*(1/p)**power+(1-p)*(0.**power)
        got=(mid*(np.arange(3)[:,None]**power)).sum(0)
        np.testing.assert_allclose(got,exact,atol=1.e-13)
    extra=1.-q/2-p
    assert (extra>=-1.e-15).all() and np.isclose(extra.max(),K) and np.isclose(extra[-1],K)
    a,b=np.meshgrid(np.arange(1,105),np.arange(1,105))
    s=np.stack([a.ravel(),b.ravel()],1)
    for t in CLOCK:
        d=32-t%32
        used=np.minimum(s[:,None],(d+32*np.arange(3))[None,:,None])
        got=remaining(s,np.full(len(s),t),used)
        expected=np.zeros_like(got)
        for j,(u,w) in enumerate(s):
            for k in range(3):
                c=d+32*k
                if min(u,w)<=c<max(u,w):
                    expected[j,k]=max(u,w)-c
                    break
        np.testing.assert_array_equal(got,expected)
        np.testing.assert_array_equal(got,remaining(s[:,::-1],np.full(len(s),t),used[:,:,::-1]))
    used[0,0,0]+=1
    try:
        remaining(s,np.full(len(s),t),used)
    except AssertionError:
        pass
    else:
        raise AssertionError('bad horizon')
    rng=np.random.default_rng(901)
    a=np.ones((288,17))
    a[:,:5]=[100.,5500.,40000.,70000.,1200.]
    h=np.ones((288,2,12))
    h[:,:,0]=42
    h[:,:,4:7]=rng.integers(100,300,size=(288,2,3))
    h[:,:,7:10]=[2300.,4800.,6000.]
    h[:,:,10:]=-1.
    a[:,11:17]=h[:,:,7:10].reshape(288,-1)
    x=calculate(a,h,400)
    b=np.array(x['held']['bound'])
    e=K*h[96:,:,4:7].sum(2).mean(0)/(1200*55.)
    np.testing.assert_allclose(b[:,0],e)
    np.testing.assert_allclose(b[:,1],e*(55+2300/1200)*(400-4)/(55*400.))
    assert np.asarray(x['intervals']['joint']).shape==(2,3,2)
    h[0,0,10]=-1.e10
    try:
        calculate(a,h,100)
    except AssertionError:
        pass
    else:
        raise AssertionError('nonpositive factor')
    print('SURVIVOR_OK: reciprocal moments, boundary enumeration, late sentinel and two normalizations')


if __name__=='__main__':
    test()
