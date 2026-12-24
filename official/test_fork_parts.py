import itertools
import numpy as np
from fork_parts import split,groups


def test_components():
    rng=np.random.default_rng(76304)
    q=rng.normal(size=(4,5,2))
    q[:,:,0]=rng.uniform(0,2,(4,5))
    x=np.r_[22,41,q.ravel()]
    a,b=split(x)
    def f(d,g):
        return (22+d)*(41-g)/(22*41)
    for key,(i,j) in enumerate([(h,None) for h in range(4)]+[(1,h) for h in (0,2,3)]):
        prev=q[j] if j is not None else np.zeros_like(q[i])
        ans=np.zeros(5)
        for path in itertools.permutations(range(5)):
            z=prev.sum(0)
            for k in path:
                after=z+q[i,k]-prev[k]
                ans[k]+=f(*after)-f(*z)
                z=after
        np.testing.assert_allclose(ans/120,(a-b)[key],atol=1e-14)
    t=np.zeros((4,8))
    t[:,2]=[1,1,1,4]
    t[:,4:6]=[[1,3],[1,1],[3,3],[8,4]]
    t[:,6]=[-1,10,3,-2]
    mask=np.array([[0,1,0,1],[1,0,0,1],[0,1,0,0],[1,1,1,1]])
    s=groups(t,mask)
    assert s[4,1].tolist()==[1.,2.,-1.] and s[4,4].tolist()==[1.,6.,-2.]
    assert s[5,1].tolist()==[1.,3.,3.] and s[6,1].tolist()==[1.,1.,10.]
    assert groups(t[:0],mask[:0]).sum()==0
    print('PASS five tasks, 7 x 120 permutations, common and exclusive records, empty mask')


if __name__=='__main__':
    test_components()
