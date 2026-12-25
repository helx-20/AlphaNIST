"""Independent coins, signed labels, saturation and fixed-number counterexample."""
from itertools import product
import numpy as np
from boundary_rule import obtain,continuation,tail_risk,train,estimate,measure


def exhaust():
    count=0
    for n in range(6):
        p=np.array([.5,.75,.81,1.,.5625][:n])
        for f,h in product(range(4),range(8)):
            a,extra=obtain(p,f,h)
            exact=np.zeros(h)
            release,added,rest=0.,0.,0.
            for keep in product((0,1),repeat=n):
                k=n-sum(keep)
                prob=np.prod(np.where(keep,p,1.-p))
                exact[:f+k]+=prob
                release+=prob*k
                added+=prob*(min(f+k,h)-min(f,h))
                rest+=prob*(k-min(f+k,h)+min(f,h))
            np.testing.assert_allclose(a,exact,atol=1.e-12)
            np.testing.assert_allclose(extra,[release,added,rest],atol=1.e-12)
            count+=1
    a,x=obtain(np.full(3328,.5),0,128)
    np.testing.assert_allclose(a,1.)
    np.testing.assert_allclose(x,[1664,128,1536])
    p=continuation(np.array([0.,.25,.5,.64,1.,5.]))
    np.testing.assert_allclose(p[:,0],[.5,.5,np.sqrt(.5),.8,1.,1.])
    np.testing.assert_array_equal(p[:,1],[.5,.5,1.,1.,1.,1.])
    for bad in ([.499],[1.00001],[np.inf],[np.nan]):
        try:obtain(np.array(bad),1,1)
        except AssertionError:pass
        else:raise AssertionError('bad probabilities')
    print(count,'exact ledgers, high-shortage and capacity saturation')


def moments():
    p=np.array([.5,.7,.8])
    z=np.array([[4.,3.,2.],[-1.,2.,1.],[.5,3.,4.]])
    x=np.array([3.,-1.,-2.])
    t=np.array([10.,1.,8.])
    dt,mean,second=0.,np.zeros(3),0.
    for k in product((0,1),repeat=3):
        prob=np.prod(np.where(k,p,1.-p))
        r=x+(np.array(k)/p-1.)@z
        mean+=prob*r
        second+=prob*(r@r)
        dt+=prob*t@(1.-np.array(k))
    y=(z*z).sum(1)
    a=tail_risk(np.c_[t,y,y],p).sum(0)
    np.testing.assert_allclose(mean,x)
    np.testing.assert_allclose(a,[dt,second-x@x,second-x@x])
    # Conditional high means are unchanged, but the high variance gain
    # is prorated by P(at least one coin exit). Check the cross term.
    out=0.
    for k in product((0,1),repeat=3):
        prob=np.prod(np.where(k,p,1.-p))
        low=x+(np.array(k)/p-1.)@z
        for left,right in product((-1.,1.),repeat=2):
            noise=left if sum(k)==3 else .5*(left+right)
            d=low+noise*z[0]
            out+=.25*prob*(d@d)
    np.testing.assert_allclose(out,second+y[0]*(1.-.5*(1.-p.prod())))
    e=measure(dict(fresh=0,base=np.ones(8),pair=np.array([[2.,4.,8.]]),
                   tail=np.empty((0,3)),low=np.zeros((3,5))),np.empty(0),p*p)[0]
    np.testing.assert_allclose(e[17:20],(1.-p.prod())*np.array([2.,4.,8.]))


def shapes():
    gen=np.random.default_rng(1)
    x=gen.normal(size=(2000,5))
    t=gen.integers(1,100,len(x))
    y=np.sign(x[:,0])*t
    z=dict(base=np.array([30,3000,6000,9000,10,20,30,500]),fit=x,tail=np.c_[t,y,y])
    model,meta=train([z])
    assert meta==train([z])[1] and meta['price']==2. and len(meta['input'])==len(meta['model'])==64
    r=estimate(model,x)
    assert (r>=0.).all() and r[x[:,0]<0.].mean()<.015 and r[x[:,0]>0.].mean()>.475
    z['tail'][:,1]=0.
    model,meta=train([z])
    np.testing.assert_array_equal(estimate(model,x),0.)
    assert meta['parts'][0]['scale']==meta['parts'][1]['scale']==0.
    print('signed, zero, repeat-fit and exact conditional moment checks OK')


if __name__=='__main__':
    exhaust()
    moments()
    shapes()
