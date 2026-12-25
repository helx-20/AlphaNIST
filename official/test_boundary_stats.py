"""Multiplicative cost, inverse law and joint dual-card resampling checks."""
import numpy as np
from boundary_stats import account,infer,bootstrap,describe,concentration


def run():
    # nr=10, nc=20. Costs 8/10 of the original, gains have a different denominator.
    row=np.array([10,500,1000,2000,400,1200,2250,20,20,120,240,
                  100,100,100,50,50,50,60,240,480,35,165,330],float)
    mean,ok,low,high,now,j,u=account(row[None])
    A,B,C,D,E,F=np.array([[50,100,200],[51,94,188],[40,110,210],[41,104,198],
                          [43,98,186],[46.75,96.75,188.5]],float)
    assert ok.all()
    np.testing.assert_allclose(now[0],[A,B,C,D,E,F])
    for i in (1,2):
        a,b,c,d,e,f=[v[0]*v[i] for v in [A,B,C,D,E,F]]
        want=np.array([b-a,c-a,d-a,e-a,f-a,e-b,e-c,e-d,e-f])/a
        np.testing.assert_allclose(mean[0,:,i-1],np.r_[want,e/([40*120,40*225][i-1])-1])
    raw=np.tile(row,(192,1))
    raw[:96]*=4
    np.testing.assert_allclose(bootstrap(raw,5),np.tile(raw.sum(0),(5,1)))
    z=infer(raw)
    assert z['valid'] and not z['passed'] and np.all(z['degenerate'])
    assert z['differences']['E-C']['raw']['joint'] is None
    raw[:,11]=raw[:,1]*2
    assert not infer(raw)['valid']
    rng=np.random.default_rng(76)
    x=row*(.99+.02*rng.random((192,23)))
    ans=infer(x)
    assert ans['passed'] and ans['critical']>1.96 and ans['family']==20
    x[:,19]=0.
    assert not infer(x)['passed']
    assert concentration(np.zeros(40))['share'] is None
    z=concentration(np.r_[4.,3.,np.zeros(99),-5.])
    assert z['share']==1. and z['k']==2 and z['signed']==2. and z['total']==7.
    x=describe([dict(tail=np.ones((4,3)),fit=np.zeros((4,5)))],
               np.array([0.,.25,.5,1.]),dict(V=[1,2],C=2))
    assert [u['n'] for u in x['bins']]==[1,1,1,1]
    assert x['impact']['binary']['affected']==2
    print('cross-products, both law directions, all 20 contrasts and safeguards OK')


if __name__=='__main__':
    run()
