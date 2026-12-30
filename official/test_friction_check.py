"""Check each profile/placement permutation and enumerate all disagreeing pairs."""
from itertools import combinations
import numpy as np
from friction_check import crossed,contrast


def check():
    rng=np.random.default_rng(1907)
    for x in (rng.integers(0,2,size=(64,2,8,8)),np.broadcast_to(np.arange(8)<3,(64,2,8,8)),
              np.broadcast_to((np.arange(8)<2)[:,None],(64,2,8,8))):
        y=np.stack([np.stack([x[:,r,np.arange(8),(np.arange(8)+j)%8] for j in (range(8) if r==0 else reversed(range(8)))],axis=1)
                    for r in range(2)],axis=1)
        z=crossed(y.reshape(64,16,8))
        np.testing.assert_array_equal(x,z)
        v=contrast(z)
        assert v['repeat_pairs']==4096 and v['repeat_flips']==np.sum(x[:,0]!=x[:,1])
        for name,X in [('moving_profile',x),('moving_lane',x.transpose(0,1,3,2))]:
            vals=X.reshape(-1,8)
            n=sum(sum(a!=b for a,b in combinations(row,2)) for row in vals)
            assert v[name]['pairs']==28672 and v[name]['flips']==n
            assert v[name]['mixed']==sum(len(set(row))>1 for row in vals)
    print('3 panels, 172032 unordered contrasts OK')


if __name__=='__main__':
    check()
