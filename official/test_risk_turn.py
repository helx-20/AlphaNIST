import itertools
import numpy as np
from risk_turn import ratio,by_slot,later


def test():
    assert later(np.array([0,64000,64001,127650,127651,128000])).tolist()==[False,False,True,True,False,False]
    rng=np.random.default_rng(1092)
    for _ in range(240):
        lo=rng.integers(0,3,6)
        lo[0]+=1
        hi=lo+rng.integers(0,3,6)
        d=rng.choice([-.9,-.4,0,.1,.7],size=6)
        w=rng.uniform(.02,4,6)
        z=np.array(list(itertools.product(*(range(a,b+1) for a,b in zip(lo,hi)))))
        v=(z@(w*d))/(z@w)
        np.testing.assert_allclose(ratio(lo,hi,w,d),[v.min(),v.max()],atol=1e-12)
    for a,b in itertools.product(range(8),repeat=2):
        size=np.array([0,a+b,0])
        for k in range(a+b+1):
            hits=np.arange(a+b)<a
            g=np.ones(a+b,dtype=np.int64)
            actual=by_slot(g,np.array([0,k,0]),size,hits,1)[0]
            valid=[sum(i<a for i in y) for y in itertools.combinations(range(a+b),k)]
            assert actual.tolist()==[min(valid),max(valid)]
    print('midpoint, horizon, 240 ratio checks and all 512 small subset bounds OK')


if __name__=='__main__':
    test()
