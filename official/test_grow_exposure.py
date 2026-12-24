from itertools import combinations
import numpy as np
from grow_exposure import missed,counts,compare


def test():
    for n in range(10):
        for put in range(n+1):
            draws=list(combinations(range(n),put))
            ref=[sum(all(i>=k for i in v) for v in draws)/len(draws) for k in range(n+1)]
            np.testing.assert_allclose(missed(n,put,np.arange(n+1)),ref,rtol=1.e-12,atol=1.e-12)
    t=np.array([0,0,2,4])
    allowed=np.array([1,1,1,0],bool)
    r=dict(when=np.array([0,1,1,100,151,152,500,650,651,671]),slots=np.array([0,1,1,2,1,2,3,2,0,1]),
           where=np.array([0,0,3,4,6,7,8]))
    r['slot']=r['slots'][r['where']]
    r['birth']=r['when'][r['where']]
    a=counts([r],allowed,t,500,2)
    assert a[0,0][0].tolist()==[4,0,2,0,0] and a[0,0][1].tolist()==[1,1,1,0]
    assert sum(a[1,0][0])==1 and a[1,0][1].tolist()==[0,0,1,0]
    b={tag:(v[0]*2,v[1]*2) for tag,v in a.items()}
    for flag in (True,False):
        z=compare([a,b,a],t,allowed,flag)
        assert z['count']==7 and z['expected'][0]==z['expected'][2]==3
        assert 2<z['expected'][1]<3
    print('Exhaustive thinning, exposure cut, copies and repeated slots passed')


if __name__=='__main__':
    test()
