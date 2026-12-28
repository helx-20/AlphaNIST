"""Brute force all three-arm permutations and lookups for small slots."""
from itertools import permutations,product
import numpy as np
from hundred_floor import count,pool


def test():
    state=np.random.default_rng(10317)
    for m in (1,2,3,4):
        slot=np.zeros(m,dtype=int)
        for j in range(8):
            t=state.integers(2,size=(m,4,3))
            v=count(t,slot)
            for k in range(4):
                x=t[:,k].T
                z=[x[0]@np.multiply(p,q) for p,q in product(permutations(x[1]),permutations(x[2]))]
                assert min(z)==v['minimum'][k] and max(z)==v['per_slot'][k]
                assert v['common'][k]==z[0]
                np.testing.assert_allclose(np.mean(z),v['shuffled'][k])
            minimum=min(sum(t[:,k,c].sum() for k,c in enumerate(p)) for p in product(range(3),repeat=4))
            assert minimum==sum(v['per_slot'])
            assert v['fixed']==min(t[:,:,c].sum() for c in range(3))
    slot=np.repeat([9,5,21,31],[3,2,1,2])
    for n in (1,4):
        for j in range(100):
            x=state.integers(2,size=(len(slot),n,3))
            out=count(x,slot)
            subtotal=pool([count(x[slot==k],slot[slot==k]) for k in np.unique(slot)])
            for k in out:
                np.testing.assert_allclose(out[k],subtotal[k])
    print('32 enumerations and 200 regrouping checks passed')


if __name__=='__main__':
    test()
