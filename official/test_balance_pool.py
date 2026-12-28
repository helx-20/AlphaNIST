"""Small CPU cases: every column exactly once, equal weights, swap monotonicity."""
import torch
import numpy as np
import itertools
from balance_pool import PERM,COL,allocate,staged,partitions


def main():
    rng=np.random.default_rng(8)
    for n in (1,2,5,18,127):
        for d in (1,4,37):
            x=rng.normal(size=(4*n,d)).astype(np.float32)
            x[::4]*=4.
            aux=rng.normal(size=(4*n,9))
            aux[:,0]=1
            p,q=staged(torch.from_numpy(x),torch.from_numpy(aux))
            z=p.numpy()
            np.testing.assert_allclose((z[:,q:]**2).sum()/(z[:,:q]**2).sum(),.03,rtol=2e-6)
            ind,rec=partitions(p,q,18)
            initial=allocate(z,19,0)
            assert sum(rec['balance'])<=np.square(z[initial].sum(1,dtype=np.float64)).sum()+1e-5
            for k,ix in ind.items():
                assert np.array_equal(ix,partitions(p,q,18)[0][k])
                w=rng.random(len(x))
                np.testing.assert_allclose(np.mean((w[:,None]*x)[ix].mean(1),axis=0),
                                           (w[:,None]*x).mean(0),atol=1e-11)
            assert np.array_equal(np.sort(allocate(np.ones_like(x),25).ravel()),np.arange(len(x)))
    for _ in range(180):
        a,b=rng.normal(size=(2,4,8))
        idx=PERM[np.argmin((a@b.T)[COL,PERM].sum(1))]
        assert abs(np.square(a+b[idx]).sum()-min(np.square(a+b[list(q)]).sum()
                   for q in itertools.permutations(range(4))))<1e-8
    print('15 column suites and 180 permutation minima passed')


if __name__=='__main__':
    torch.set_num_threads(1)
    main()
