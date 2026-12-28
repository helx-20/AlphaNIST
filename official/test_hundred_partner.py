"""Enumerate ordered alternatives explicitly, including slots with a single trial."""
import numpy as np
from hundred_partner import group,result


def check(y,k):
    t=result(group(y,k))
    p=np.zeros((3,3))
    u=b=c=d=eligible=0
    for i,w in enumerate(y):
        f=y[k==k[i]]
        if len(f)==1:
            u+=int(w>0)
            continue
        eligible+=int(w>0)
        choices=np.flatnonzero(k==k[i])
        for j in choices:
            if i!=j:
                p[w,y[j]]+=1/(len(f)-1)
        if w:
            b+=int(np.count_nonzero(f)==1)
            c+=int(np.count_nonzero(f)>=2)
            d+=int(np.all(f>0))
    np.testing.assert_allclose(t['pairs'],p)
    assert t['failures']==u+b+c and t['eligible_failures']==eligible
    assert t['one_only']==u+b and sum(t['all_failed'])==d
    assert t['repeat_share'] is None if not eligible else abs(t['repeat_share']-p[1:,1:].sum()/eligible)<1e-12


if __name__=='__main__':
    for n in (1,2,4,12):
        for a in (0,1,2):
            for ix in (np.arange(n),np.zeros(n,int)):
                check(np.full(n,a),ix)
    g=np.random.default_rng(56116)
    for _ in range(500):
        n=int(g.integers(2,70))
        check(g.integers(0,3,size=n),g.integers(0,max(n//2,1),size=n))
    print('524 ordered-trial enumerations matched')
