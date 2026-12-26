"""Explicit enumeration of unequal batches including an absent class."""
import numpy as np
from failure_means import FIELDS,Cross,energy


def run():
    rng=np.random.default_rng(8101)
    p=43
    a,b=rng.standard_normal((2,p))
    d=rng.uniform(.01,3.,p)
    ref=Cross(d,a,b)
    mixed=[]
    for r,n in enumerate([5,0,7,10]):
        code=(np.arange(n)%max(r,1))
        w=rng.uniform(.1,2.1,n)
        y=rng.standard_normal((n,p))
        t=rng.integers(1,351,n)
        z=(w[:,None]*y)
        mask=code[:,None]==np.arange(3)
        v=mask.T@z
        norm=np.c_[np.sum(y*y,1),np.sum((y*d)**2,1)]
        centered=np.stack([np.sum(((y-t[:,None]*a)*s)*((y-t[:,None]*b)*s),1)*w**2 for s in (1.,d)],1)
        tab=energy(code,t,w,norm,centered,v)
        assert tab.shape==(3,len(FIELDS))
        np.testing.assert_allclose(tab[:,9:11].sum(0),np.array([np.sum(z*z),np.sum((z*d)**2)]))
        ref.add(v,tab)
        mixed.append((n,[mask.T@(z-(w*t)[:,None]*c) for c in (0.,a,b)]))
    out=ref.finish()
    assert out['roots']==22 and out['denominator']==2*(35+50+70)
    for u,s in enumerate((1.,d)):
        for k,terms in enumerate(([(0,0)],[(1,2),(2,1)])):
            num=np.zeros((3,3))
            den=0
            for i,(ni,x) in enumerate(mixed):
                for j,(nj,y) in enumerate(mixed):
                    if i==j:continue
                    for a1,b1 in terms:
                        num+=(x[a1]*s)@(y[b1]*s).T
                        den+=ni*nj
            np.testing.assert_allclose(num/den,out['mean'][u][k],rtol=1.e-11,atol=1.e-10)
    for bad,badvec in [(-norm,v),(norm,v*1000.)]:
        try:energy(code,t,w,bad,centered,badvec)
        except AssertionError:continue
        raise AssertionError('invalid energy')
    print('Uncentered and centered, all off-diagonal products, absent classes and varying counts verified')


if __name__=='__main__':
    run()
