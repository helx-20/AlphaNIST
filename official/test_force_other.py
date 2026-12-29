"""Brute force for the four held-out bins, exposure standardization and paired counts."""
import numpy as np
from force_other import leaveout,histogram,standardized


def slow(q,s):
    out=[]
    for i,u in enumerate(s):
        other=[v for j,v in enumerate(q) if j!=i and u==s[j]]
        out.append(3 if not other else 0 if any(v in (1,2,3) for v in other)
                   else 1 if any(other) else 2)
    return out


def test():
    rng=np.random.default_rng(84)
    for i in range(600):
        m=rng.integers(1,35)
        s=rng.integers(0,13,m)
        q=rng.integers(0,6,m)
        out,n=leaveout(q,s)
        assert out.tolist()==slow(q,s)
        for j in range(m):
            q2=q.copy()
            q2[j]=(q[j]+3)%6
            assert leaveout(q2,s)[0][j]==out[j] and n[j]==sum(s==s[j])
    q=np.array([1,0,5,5,4,0,0])
    s=np.array([0,0,1,2,2,3,3])
    assert leaveout(q,s)[0].tolist()==[2,0,3,1,1,2,2]
    y=rng.integers(0,6,(2,3,8))
    g=rng.integers(0,4,y.shape)
    n=rng.integers(1,4,y.shape)
    z=standardized(g,n,y)
    v=np.zeros_like(z)
    for (b,t,j),i in np.ndenumerate(g):
        obs=y[b,t,n[b,t]==n[b,t,j]]
        for x in obs:
            v[i,x]+=1/len(obs)
    np.testing.assert_allclose(z,v)
    new=(y+1)%6
    a=histogram(g,y,new)
    assert a.shape==(3,4,6,6)
    np.testing.assert_array_equal(a.sum(-1),histogram(g,y))
    np.testing.assert_array_equal(a.sum(-2),histogram(g,new))
    print('600 explicit exclusions, changed targets, singleton, grouping and two margins passed')


if __name__=='__main__':
    test()
