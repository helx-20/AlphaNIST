"""Enumerate every pair of worlds without using the product formula."""
import numpy as np
from root_check import recount,report
from itertools import combinations


def test():
    rng=np.random.default_rng(120477)
    m=rng.integers(2,size=(64,10,8)).astype(bool)
    ok=rng.integers(2,size=(64,10)).astype(bool)
    d=recount(m,ok)
    for j in range(10):
        diffs=sum((m[:,j,x]!=m[:,j,y]).sum() for x,y in combinations(range(8),2))
        assert d['flips'][j]==diffs
        assert d['mixed_exact'][j]==sum(bool(ok[i,j]) and len(set(m[i,j]))>1 for i in range(len(m)))
    labels=[dict(key=i%20,witness=(4 if i<9 else 1),first=i<35,orig=int(i<35),case=i,task=0)
            for i in range(len(m))]
    obs=np.zeros((*m.shape,6))
    obs[...,1]=m
    obs[...,4]=np.where(m,50.001,50.)
    z=report(labels,obs,dict(row=[i%20 for i in range(64)],phase='formal',order=list(range(20)),exact=ok[:20]))
    assert sum(v['n'] for v in z['groups'].values())==64
    obs[0,0,0,4]=50 if m[0,0,0] else 51.
    try:
        report(labels,obs,{'phase':'formal'})
    except AssertionError:
        pass
    else:
        raise AssertionError('force mismatch')
    print('17,920 pairs, grouping and exact force boundary passed')


if __name__=='__main__':
    test()
