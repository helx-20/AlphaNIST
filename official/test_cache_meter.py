"""Exercise replay lineage and RNG independence on CPU without a simulator."""
from types import SimpleNamespace
import torch
import numpy as np
from cache_meter import snapshot,install,Prefix,schedule,serial
from return_index import COIN
from shuffle_replay import perm_seed


def test():
    b=Prefix(5,12,'cpu',40,0)
    ids=torch.tensor([4,4,4,5,6])
    age=torch.tensor([14,12,18,34,7])
    unsafe=torch.ones(5,dtype=torch.bool)
    assert b.put(49,ids,age,unsafe).tolist()==[0,3]
    assert b.clock[ids].tolist()==[7,7,7,27,0]
    cache=torch.full((12,87),float('nan'))
    cache[4:6]=torch.arange(87).float()[None]
    cache[4:6,72:74]=torch.tensor([[4.,7.],[5.,27.]])
    b.pick(ids)
    donor=SimpleNamespace(bank=b,calls=50,cache=cache)
    arch=snapshot(donor,50)
    assert arch['items'][2].tolist()==[4,5]
    archive=cache[4:6].clone()
    histories=[]
    for seed in [103,104,103]:
        h=SimpleNamespace(bank=Prefix(5,12,'cpu',seed,50),calls=0,cache=torch.zeros_like(cache))
        install(h,arch)
        assert torch.equal(h.cache[4:6],archive) and not h.cache[6].any()
        assert h.bank.offset.sum()==0 and h.bank.src[6]>=0 and h.bank.clock[6]==0
        got=h.bank.pick(ids.repeat(20))
        histories.append(got)
        u=np.random.Generator(np.random.PCG64(COIN+seed)).integers(0,2**32,size=100,dtype=np.uint32)
        assert torch.equal(got,torch.where(torch.tensor(u<2**31),b.clock[ids.repeat(20)],0))
        assert int(h.bank.available)==80
        h.bank.offset[0]=7
        arm=h.bank.put(0,ids,age,unsafe)
        assert arm.tolist()==[1,3] and h.bank.src[4]==50*5+3 and h.bank.clock[4]==5
        h.cache[4:6].zero_()
        h.bank.put(1,ids,age*0,unsafe)
        assert h.bank.src[4]==51*5+3 and h.bank.clock[4]==0
        assert b.src[4]==49*5+4 and b.clock[4]==7
    assert torch.equal(histories[0],histories[-1]) and not torch.equal(*histories[:2])
    assert torch.equal(archive,cache[4:6])
    assert torch.equal(archive,arch['items'][-1])
    out=set()
    for run in ('pilot','formal'):
        donor,ticks,batches=schedule(run)
        assert (ticks,len(batches))==((512,2) if run=='pilot' else (16384,64))
        for i in [donor,*batches]:
            for r in (0,1):
                seed=97000000+20*i+r
                seeds=[seed,seed+2,seed+8,seed+5,seed+COIN]
                if i!=donor:
                    seeds.extend(perm_seed(serial(i),r,j) for j in (0,1))
                for z in seeds:
                    assert z not in out
                    out.add(z)
    print('Verified no restored live lanes or RNG, per-batch copies, source recency, warm tie and seed sets',len(out))


if __name__=='__main__':
    test()
