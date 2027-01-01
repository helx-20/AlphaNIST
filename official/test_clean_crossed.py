"""Enumerate all four-way outcome patterns and compute cluster uncertainty independently."""
from itertools import product
from math import isclose
from statistics import NormalDist
import numpy as np
from clean_crossed import measure, summary, Z


def test():
    raw=np.array(list(product(range(4), repeat=4)))
    r=summary(raw)
    assert r['counts']==[[64]*4]*4
    for i,row in enumerate(raw):
        s=summary(row[None,:])
        bits=[int(z==0) for z in row]
        a,b,c,d=bits
        assert s['cells'].index(1)==int(''.join(map(str,bits)),2)
        assert s['delta']==[b-a,d-c,c-a,d-b,d-c-b+a]
    assert isclose(10*(1-NormalDist().cdf(Z)),.05)
    for seed in range(40):
        rng=np.random.default_rng(seed)
        ids=rng.integers(0,19,500)
        x=rng.integers(0,4,(len(ids),4))
        n,v=measure(x,ids)
        assert n==len(set(ids))
        a,b,c,d=(x.T==0).astype(int)
        for q,y in zip(v,[b-a,d-c,c-a,d-b,d-b-(c-a)],strict=True):
            m=sum(y)/len(y)
            r=sum(sum(y[i]-m for i in np.flatnonzero(ids==j))**2 for j in set(ids))
            assert isclose(r*n/(n-1),q,abs_tol=1e-9)
    assert np.array_equal(measure(np.zeros((4,4),int),np.arange(4))[1],np.zeros(5))
    assert summary(raw[:0])['cells']==[0]*16
    for z,slots in [(raw[:,:3],ids),(raw+1,np.arange(len(raw))),(raw,np.zeros(len(raw),int))]:
        try:
            measure(z,slots)
        except AssertionError:
            continue
        raise AssertionError('invalid input accepted')
    print('OK 256 patterns, 40 cluster cases and 3 invalid inputs')


if __name__=='__main__':
    test()
