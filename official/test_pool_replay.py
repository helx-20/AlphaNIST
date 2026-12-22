"""Exercise the diagnostic shadow against the exact production allocator on CPU."""
import numpy as np
import torch

from light_split import plan
from pool_replay import assignment, summarize


def parity(protect=False):
    n=4096
    ticks=45
    prng=np.random.default_rng(601)
    g=torch.Generator().manual_seed(151)
    task=prng.integers(0,5,n)
    c=prng.integers(0,28,(ticks,n)).astype('f')/50
    t=prng.integers(0,11,(ticks,n)).astype('f')/30
    root=np.arange(n)
    count=n
    age=prng.integers(0,300,n)
    weight=torch.ones(n)
    coins=np.zeros((ticks,5,n//4),int)
    fields=[]
    for i in range(ticks):
        options={'low_score':torch.from_numpy(c[i].astype(float)+t[i])} if protect else {}
        p=plan(*(torch.from_numpy(x) for x in (task,age)),weight,torch.from_numpy(c[i]),g,
               quota=50,**options)
        fan=np.zeros(n,int)
        fan[p.src.numpy()]=p.fan
        pool=np.zeros(n,bool)
        drawn=pool.copy()
        pool[p.keep.numpy()]=True
        pool[p.dst.numpy()]=drawn[p.dst.numpy()]=True
        fields.append((task.copy(),age.copy(),root.copy(),fan,pool,drawn))
        for j in range(5):
            draws=p.drop.numpy()[task[p.dst.numpy()]==j]
            coins[i,j,:len(draws)]=draws
        weight[p.src]/=p.fan
        weight[pool]=4/3
        age+=8
        end=(age>=350)|(prng.random(n)<.18)
        root[end]=count+np.arange(end.sum())
        count+=end.sum()
        task[end]=prng.integers(0,5,end.sum())
        age[end]=prng.integers(0,8,end.sum())
        weight[end]=1
    b,a,r,*expected=map(np.stack,zip(*fields))
    for x,y in zip(assignment(b,a,r,c,t,coins,protect,True),expected,strict=True):
        assert np.array_equal(x,y)


def exact():
    roots=np.array([[0,1,2,3],[0,1,4,5]])
    task=roots*0
    label=np.array([[2,1,0,0],[2,1,2,0]])
    pool=label>=0
    lost=np.array([[1,0,0,0],[1,0,0,0]],bool)
    a=summarize(roots,task,label,pool,lost)
    assert a['expected_starts']['total']==[.75,7/16,11/16]
    assert a['expected']['total']==[.75,.5,.75]
    assert a['drawn_starts']['total']==[0,0,1]
    assert a['drawn']['total']==[0,0,2]


if __name__=='__main__':
    torch.set_num_threads(1)
    exact()
    parity()
    print('POOL_REPLAY_OK')
