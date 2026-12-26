import numpy as np
from path_retreat import alarm,XY,DEPTH,before


def test():
    rng=np.random.default_rng(71986)
    n,t=1000,31
    depth=DEPTH[rng.integers(5,size=n)]
    d=rng.uniform(0,.018,(n,t))
    z=rng.uniform(-.022,.021,(n,t))
    length=rng.integers(1,t+1,size=n)
    a,b=alarm(d,z,depth[:,None],np.arange(t)[None,:]<length[:,None])
    for j,v in enumerate(depth):
        r=np.hypot(d[j],z[j]+v)
        q=np.where((d[j]<=v)&(abs(z[j])<=v),r,np.inf)
        for m,expected in [(t,a[j]),(5,b[j])]:
            ix=-1
            for k in range(2,length[j]):
                sl=max(0,k-m+1)
                if r[k-1]>=min(q[sl:k-1])+XY and r[k]>=min(q[sl:k])+XY:
                    ix=k
                    break
            assert ix==expected
    p=np.zeros((2,150))
    p[:,6:35:7]=1.
    p[0,2:35:7]=[-.009,-.009,-.005,-.004,-.003]
    assert before(p,np.array([1,1])).tolist()==[True,False]
    print('PATH_RETREAT exhaustive subhistory, masks, one observation, ordered poses')


if __name__=='__main__':
    test()
