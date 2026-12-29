"""Cross-check matching against brute-force search and exact small tables."""
import numpy as np
from risk_match import top, pairs, measure, differences


def brute(t,a,r):
    ids=list(np.flatnonzero(a[:,3]))
    out=[]
    while True:
        cand=[]
        for i in ids:
            for j in ids:
                if t[i]!=t[j] or (a[i,4]>0)==(a[j,4]>0):
                    continue
                if not np.array_equal(a[i,1:4],a[j,1:4]) or r[j]<r[i]:
                    continue
                if r[j]/r[i]<=1.10:
                    cand.append((r[j]/r[i],i,j))
        if not cand:
            return sorted(out)
        _,i,j=min(cand)
        out.append((i,j) if a[i,4]>0 else (j,i))
        ids.remove(i)
        ids.remove(j)


def test():
    rng=np.random.default_rng(109)
    for _ in range(130):
        n=16
        t=rng.integers(0,2,n)
        r=rng.uniform(.07,.086,n)
        a=np.zeros((n,8),dtype=np.int64)
        a[:,1]=rng.integers(10,12,n)
        a[:,2]=a[:,3]=1
        a[:,4]=rng.integers(0,2,n)
        got=sorted(map(tuple,pairs(t,a,r)))
        assert got==brute(t,a,r)
    np.testing.assert_allclose(top(np.array([2,1,1,0]),.5),[1,.5,.5,0])
    np.testing.assert_allclose(top(np.ones(31)),.1)
    a=np.zeros((8,8),dtype=np.int64)
    a[:,1]=40
    a[:,2]=a[:,3]=2
    a[::2,4]=2
    r=np.array([.08,.08,.10,.104,.10,.101,.20,.202])
    task=np.repeat([0,1],4)
    ids=pairs(task,a,r)
    assert len(ids)==4 and np.unique(ids).size==8
    z=differences(ids,r,measure(a))
    np.testing.assert_allclose(z['delta'],[.05,-.05,0,0])
    a[0,1]+=1
    a[2,2]+=1
    a[5,3]-=1
    task[6]+=1
    assert len(pairs(task,a,r))==0
    print('130 exhaustive greedy comparisons, tie shares, rates and exact historical checks passed')


if __name__=='__main__':
    test()
