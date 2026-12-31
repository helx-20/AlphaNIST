import numpy as np
from lift_rest import onset


def gold(g,r,h):
    return next((j+1 for j in range(4,len(g))for i in range(j-3)
                 if max(g[i:j+1])<=25 and min(r[j]-r[i],h[j]-h[i])>=20),None)


if __name__=='__main__':
    rng=np.random.default_rng(1304120)
    checks=0
    for size in [1,4,5,9,23,53]:
        for _ in range(150):
            g,r,h=rng.integers(0,32,(3,size))
            assert onset(g,r,h)==gold(g,r,h)
            checks+=1
    g=np.full(5,25.)
    p=np.arange(5)*5
    assert onset(g,p,p)==5
    g[2]+=1e-5
    assert onset(g,p,p) is None
    print(checks,'first-crossing enumerations and edge cases passed')
