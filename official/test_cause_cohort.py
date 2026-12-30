"""Check the grouping without privileged trajectories or a GPU."""
import numpy as np
from cause_cohort import score


def bad(x,y):
    try:
        score(x,y)
    except AssertionError:
        return
    raise AssertionError('invalid sample was silently accepted')


def check():
    rng=np.random.default_rng(12084)
    for i in range(250):
        size=i+1 if i else 102400
        x=rng.integers(0,6,size,dtype=np.int8)
        y=rng.integers(0,5,size,dtype=np.int8)
        if i<6:
            x.fill(i)
        s=score(x,y)
        # Direct disjoint set differences, independent of the histogram and its arithmetic.
        prior=set(np.flatnonzero(x<5))
        clues=set(np.flatnonzero(x<4))
        now=set(np.flatnonzero(y!=0))
        assert s['fail']==len(now)
        assert s['nonclue']==len(now-clues)
        assert s['new']==len(now-prior)
        assert s['other_lift']==len(prior-clues-now)
        assert s['clue_lift']==len(clues-now)
        t=np.array([[np.count_nonzero((x==j)&(y==k)) for k in range(5)] for j in range(6)])
        p=rng.permutation(size)
        assert np.array_equal(t,s['table']) and np.array_equal(t,score(x[p],y[p])['table'])
    a=np.arange(5)
    for x,y in [(a+2,a),(a-1,a),(a,a-1),(a,a+1),(a,a.astype(float)),(a[:0],a[:0]),
                (a,a[1:]),(a,a[:,None]),(a[:,None],a),(a.astype(float),a),(a.astype(bool),a)]:
        bad(x,y)
    print('OK 250 paired sets with all cells and 11 invalid inputs')


if __name__=='__main__':
    check()
