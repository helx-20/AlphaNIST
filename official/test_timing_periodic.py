"""All 16 joint draw outcomes for two quartets. Include lane permutations and ties."""
from itertools import product
from types import SimpleNamespace
import numpy as np
import torch

from timing_periodic import groups, match, replay, NAMES


def check():
    a = np.arange(8).reshape(2,4)
    rng = np.random.default_rng(863)
    for b in (a,np.roll(a,1,axis=1),a[::-1],a+10,*[rng.permutation(12)[:8].reshape(2,4) for _ in range(24)]):
        got = match(a,b)
        exact = []
        for i,j in product(range(4),repeat=2):
            z = (np.arange(2),[i,j])
            exact.append(len(np.intersect1d(a[z],b[z])))
            g = torch.as_tensor(b.copy())
            off = torch.tensor([i,j])
            rotated = g.gather(1,(off[:,None]+torch.arange(4)[None,:])%4)
            obj = SimpleNamespace(dst=rotated[:,0],keep=rotated[:,1:],drop=off)
            assert np.array_equal(groups(obj),b)
        assert got['expected']==np.mean(exact)
    for quota in (50,100):
        task = np.tile(np.arange(2560)%5,(3,1))
        age = rng.integers(1,100,size=task.shape)
        age[0,:] = 0
        age[1,task[1]==3] = 0
        x = rng.random(task.shape)
        x[:,:100] = .5
        scores = dict(zip(NAMES,(x,x,1-x),strict=True))
        out,table = replay(task,age,scores,quota)
        assert np.array_equal(out[NAMES[0]],out[NAMES[1]])
        assert all((v[0]==0).all() for v in out.values())
        t = table[NAMES[0]+'_vs_'+NAMES[1]]['total']
        n = 9*(512//quota)
        extra = n+18*(512//(4*quota))
        assert t['sources']==t['shared_sources']==n
        assert t['copies']==t['shared_copies']==t['expected']==t['observed']==extra
        assert t['aligned']==t['common']==4*extra
        u = table[NAMES[0]+'_vs_'+NAMES[2]]['total']
        assert u['copies']==extra and u['shared_copies']==u['shared_sources']==u['common']==0


if __name__=='__main__':
    torch.set_num_threads(1)
    check()
    print('PERIODIC_OK')
