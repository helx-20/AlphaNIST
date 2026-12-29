import numpy as np
from fresh_carry import one,explain,combined,origin


def test():
    a=np.array([[1.,0,0],[6,2,1]])
    b=np.array([[0.,1,0],[6,2,1]])
    p,c=one(a,b)
    np.testing.assert_allclose(c,[[0,0,0,0],[0,1,-1,0]])
    np.testing.assert_allclose(p[1,1],[0,0,2/9,-2/9,0])
    z,_=one(3*a,a)
    np.testing.assert_allclose(z[:,:,1],2*a,atol=1e-12)
    np.testing.assert_allclose(z[:,:,[0,2,3,4]],0,atol=1e-12)
    a[1]=0
    try:
        one(a,b)
    except ValueError:
        pass
    else:
        raise AssertionError('missing exposure wrongly treated as zero hazard')
    for seed in range(25):
        rng=np.random.default_rng(seed)
        m=rng.random((2,5,350,3))**5
        m[:,:,:349,2]=0.
        m[:,:,349,2]+=1e-5
        a,b=m
        v,c=explain(a,b)
        r,d=explain(b,a)
        np.testing.assert_allclose(v,-r,atol=1e-12)
        np.testing.assert_allclose(c,-d,atol=1e-12)
        np.testing.assert_allclose(v.sum(-1),a-b,atol=1e-12)
        assert not c[:,:,3].any()
        combined(v)
        for t in range(5):
            back=origin(a[t],b[t],v[t])
            assert not back[-1].any() and not back[:,2].any()
            np.testing.assert_allclose(back.sum(0),v[t,32:,1,:].sum(0)[[3,2,4]],atol=1e-11)
        if seed in (0,1):
            # Independent expansion: directly sum all previous inflows at ages 33 and 350.
            for i in (32,349):
                x,y=[np.stack([h[j:].sum() for j in range(len(h))]) for h in (a[0],b[0])]
                h=a[0]/x[:,None]
                g=b[0]/y[:,None]
                j=(h+g)/2
                prop=np.array([np.prod(1-j[r+1:i].sum(1)) for r in range(i)])
                add=-(prop[:,None]*.5*(x[:i]+y[:i])[:,None]*(h-g)[:i]).sum(0)
                np.testing.assert_allclose(c[0,i,1:],add[[1,0,2]],atol=1e-12)
    print('competing risks, signed differences, missing exposure, 25 complete panels and direct histories passed')


if __name__=='__main__':
    test()
