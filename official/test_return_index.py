"""Chronology, tie, short-failure expiry, clock limits and detached RNG."""
import torch
import numpy as np
from return_index import Index,COIN

seed=80
g=torch.Generator().manual_seed(3471)
state=torch.random.get_rng_state()
index=Index(64,33,'cpu',seed)
slot=torch.arange(64)%33
age=torch.arange(64)+9
flag=torch.ones(64,dtype=torch.bool)
index.offset[0]=1
index.put(8,slot,age,flag)
assert index.clock[0]==age[33]+1-8
assert index.clock[1]==age[1]+1-8
index.offset.zero_()
age[0]=7
age[1]=349
keep=index.put(9,slot,age,flag)
assert 0 not in keep and 33 not in keep and 1 in keep and index.clock[0]==0 and index.clock[1]==342
draws=0
for i in range(3000):
    n=int(torch.randint(0,65,(),generator=g))
    index.pick(slot[:n])
    draws+=n
assert draws>65536
u=np.random.Generator(np.random.PCG64(seed+COIN)).integers(0,2**32,size=draws,dtype=np.uint32)
clock=torch.cat([index.clock[slot[:len(t)]] for t in index.log]).long()
expected=(u<2**31)*clock.numpy()
a,b=torch.cat(index.log).T
assert np.array_equal(expected,b.numpy())
assert ((a>=0)==(b>0)).all()
assert torch.equal(state,torch.random.get_rng_state())
print('RETURN_INDEX_OK',draws)
