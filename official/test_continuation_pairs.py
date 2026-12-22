from itertools import combinations
import numpy as np
from continuation_pairs import aggregate, describe, select, slot_intervals


def test():
    rng = np.random.default_rng(17)
    keys = np.repeat(np.arange(40),np.arange(1,41))
    rng.shuffle(keys)
    n = len(keys)
    steps = rng.integers(1,351,(n,2))
    bad = rng.random((n,2)) < .25
    slow = (~bad)&(rng.random((n,2)) < .12)
    first,rev,x = aggregate(keys,steps,bad,slow)
    assert np.array_equal(keys[first][rev],keys)
    for key,i in enumerate(first):
        ix = keys==keys[i]
        failure = (bad|slow)[ix].ravel()
        pairs = np.asarray(list(combinations(failure,2)))
        assert x['n'][key] == len(failure)
        assert abs(x['mixed'][key]-(pairs[:,0]!=pairs[:,1]).mean()) < 1e-13
        assert abs(x['both'][key]-pairs.all(1).mean()) < 1e-13
        assert abs(x['clean'][key]-(~pairs).all(1).mean()) < 1e-13
    g = np.repeat([0,1,2,3],[1,7,12,20])
    masks = {}
    for div in (2,4):
        a = select(g,np.zeros(40),div)
        assert a[0] and a[1] and a[8] and a[20]
        assert np.array_equal(np.bincount(g[a]),(np.bincount(g)+div-1)//div)
        b = select(g,np.arange(40)/40,div)
        assert b[-1] and b[7] and b[19] and b[0]
        masks = dict(safety=a,alt=b,copy=a.copy())
    out = slot_intervals(x,np.arange(40)%10,masks,100)
    for k in ('mixed_per_10k','failed_per_10k'):
        assert out['copy'][k]['interval'] == [0.,0.]
        gap = describe(x,b)['equal_pairs'][k]-describe(x,a)['equal_pairs'][k]
        assert abs(gap-out['alt'][k]['change']) < 1e-10
    _,_,y = aggregate(np.array([3,2,2]),np.array([[3,2],[4,2],[6,8]]),
                      np.array([[1,0],[1,1],[1,1]],bool),np.zeros((3,2),bool))
    r = describe(y,np.ones(2,dtype=bool))
    assert r['equal_pairs']['mixed']==.5 and r['raw']['failed']==5
    assert r['equal_pairs']['actions']==15 and r['equal_pairs']['failed']==3
    assert abs(r['equal_pairs']['mixed_per_10k']-1e4/15)<1e-10
    assert abs(r['equal_pairs']['failed_per_10k']-2e3)<1e-10
    print('CONTINUATION_PAIRS_OK')


if __name__=='__main__':
    test()
