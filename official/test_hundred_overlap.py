"""Use explicit same-trial and distinct-trial loops as a reference."""
import numpy as np
from hundred_overlap import one,summary


def check(a,b,ids):
    t=one(a,b,ids)
    q=np.zeros_like(t)
    for i in set(ids):
        rows=np.flatnonzero(ids==i)
        n=len(rows)
        x=sum(int(a[r]) for r in rows)
        y=sum(int(b[r]) for r in rows)
        same=sum(int(a[r] and b[r]) for r in rows)
        other=sum(int(a[r] and b[s]) for r in rows for s in rows if r!=s)
        q[int(n>=2),min(x,2),min(y,2)]+=[1,n,x,y,same,other/max(1,n-1)]
    np.testing.assert_allclose(q,t)
    v=summary(t)
    assert v['scaled']==sum(v['by_native']) and v['hypothetical_remaining']==sum(v['by_native'][:2])
    u=summary(one(b,a,ids))
    assert u['repeat']==[v['repeat'][1],v['repeat'][0],v['repeat'][2]]
    assert abs(u['other_failure']-v['other_failure'])<1e-10 and u['same_failure']==v['same_failure']


if __name__=='__main__':
    g=np.random.default_rng(8147)
    for _ in range(750):
        n=int(g.integers(1,60))
        check(g.integers(0,2,n),g.integers(0,2,n),g.integers(0,n,n))
    print('750 paired noise cross-tabs checked')
