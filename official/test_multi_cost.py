from itertools import product
import numpy as np
from multi_cost import assign,costs,benefit,evaluate


def test():
    rng=np.random.default_rng(43881)
    tries=0
    for n in range(6):
        for h in range(6):
            for cap in (2,3,4):
                for j in range(8):
                    g=rng.integers(0,20,n).astype(float)
                    d=rng.integers(0,6,n).astype(float)
                    score=lambda a:np.sum(2*g*a/(1.+a)-a*d)
                    ok=(np.asarray(x) for x in product(range(cap),repeat=n) if sum(x)<=h)
                    z=assign(g,d,h,cap)
                    assert abs(score(z)-max(score(a) for a in ok))<1.e-12
                    tries+=1
    g=np.array([6.,6.,2.,2.,1.])
    z=assign(g,g*0,3)
    assert z.tolist()==[2,1,0,0,0]
    w=np.array([7,2,3,5,1])
    count,v,ids=benefit(g,g*0,w,np.array([2,3,7]),np.array([3,6,4]),np.array([-4.,1.,9.]),3)
    assert ids.tolist()==[7,2,3] and count.tolist()==[1,1,1,0,0,0,2,0,1,0]
    np.testing.assert_allclose(v,[13,6,11,8])
    assert assign(g,10*g,5).sum()==0
    assert assign(np.array([100.,30.,25.,8.]),np.zeros(4),2).tolist()==[2,0,0,0]
    # Conditional sampling with shared prefix: expected reduction w.r.t. zero extra copies.
    for p in (.04,.5,.94):
        for k in (1,2,3,4):
            y=np.asarray(list(product((0,1),repeat=k)))
            a=y.sum(1)
            mass=p**a*(1-p)**(k-a)
            value=np.sum((a/k-p)**2*mass)
            ref=evaluate(np.array([k-1]),np.array([1.]),np.array([p*(1-p)/2]))[1]
            assert abs(value+ref-p*(1-p))<1.e-13
    print(tries,'resource allocations and 12 binary variance checks passed')


if __name__=='__main__':
    test()
