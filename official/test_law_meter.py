"""Independent checks on proposals, offsets, permutations and cross-batch algebra."""
from pathlib import Path
from itertools import permutations
from collections import Counter
import sys,torch
import numpy as np
from shuffle_replay import perm_seed
from law_meter import ARMS,read,schedule,serial,sequence,fingerprint,TARGET,TABLES,RATIO
from law_gram import cross,base


def reject(fn):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError('accepted incorrect input')


def test():
    orders=Counter(sequence(i) for i in schedule('formal'))
    assert set(orders)==set(permutations(ARMS)) and set(orders.values())=={16}
    seen=set()
    for part in ('pilot','formal'):
        for i in schedule(part):
            for rank in (0,1):
                for seed in [97000000+20*i+rank+j for j in (0,2,5,8)]+[perm_seed(serial(i),rank,j) for j in (0,1)]:
                    assert seed not in seen
                    seen.add(seed)
    assert len(seen)==98*2*6
    reject(lambda:sequence(1151096))
    reject(lambda:schedule('other'))
    a=torch.randn(10,3,3,43,dtype=torch.double)
    for j,row in enumerate(cross(a)):
        for k in range(3):
            np.testing.assert_allclose(row['self'][k],a[j,k]@a[j,k].T,atol=1e-13)
            np.testing.assert_allclose(row['other'][k],sum(a[j,k]@a[i,k].T for i in range(len(a)) if i!=j),atol=1e-13)
    for m in ARMS:
        row=dict(mode=m,index=1151000,rank=0,ticks=384,seed=97000000+20*1151000,
                 table=TABLES[m],ratio=RATIO[m],count=[0,14,10,2,2],starts=4110,slots=3878)
        row.update({k:'a'*64 for k in ('initial','initial_slots','material','action','first_rng','resets')})
        check=lambda r:base(r,1151000,0,384,m)
        check(row)
        for key,value in [('table','0'*64),('ratio','0'*64),('loaded',0),('starts',4109),('rank',1)]:
            reject(lambda:check({**row,key:value}))
    print('six orders, 1176 seeds, 15 negative and 90 product checks ok')


if __name__=='__main__':
    test()
    if len(sys.argv)==2:
        root=Path(sys.argv[1])
        with np.load(root/'slotSample80.npz',allow_pickle=False) as f:
            p=torch.from_numpy(f['p'])
        assert fingerprint(p)==TARGET
        x=root/'repeatTables112.npz'
        reject(lambda:read(x,p.roll(1)))
        reject(lambda:read(root/'slotQ80.npy',p))
        labels=read(x,p)
        assert tuple(labels)==('X','S')
        for name,(_,q,cdf,w,stamp) in labels.items():
            assert stamp==TABLES[name]
            torch.testing.assert_close(cdf.diff(prepend=torch.zeros(1,dtype=q.dtype)),q,atol=1.e-10,rtol=0.)
            torch.testing.assert_close(w,(p/q).float(),rtol=0.,atol=0.)
            print(name,len(q),round(float(w.max()),6),float(q@w.double()))
