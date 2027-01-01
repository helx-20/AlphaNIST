"""Balanced integer quotas. Choose the circular order BEFORE the uniform shift."""
from functools import lru_cache
from itertools import combinations
import numpy as np
import torch

SIZE=20
BETA=.9


def old():
    j=np.arange(20)
    return (2*(j//4))%5+10*(j%2)+5*((j%4)//2)


def weights():
    return (1-BETA)*BETA**np.arange(19,-1,-1)


def design():
    """A small menu independent of the minibatch draw, including the deployed order."""
    w=weights()
    y=w-w.mean()
    ans=[old()]
    for step in (1,3,7,9):
        ans.append(step*np.arange(20)%20)
        ans.append((step*old())%20)
    # Interleave heavy and light time positions to balance the weight of intervals.
    for first in range(10,20):
        order=[first]
        used={first}
        val=y[first]
        while len(order)<20:
            t=min((t for t in range(20) if t not in used),key=lambda t:(abs(val+y[t]),t))
            used.add(t)
            order.append(t)
            val+=y[t]
        ans.append(np.argsort(order))
    # Best-improvement pair swaps for the average and the separate interval lengths.
    # Rotations of one order have identical risk. Do not fit to the evaluation set.
    pairs=np.array(list(combinations(range(20),2)))
    perm=np.tile(np.arange(20),(len(pairs),1))
    perm[np.arange(len(pairs))[:,None],pairs]=pairs[:,::-1]
    for n in (0,2,3,4,5,6,7,8,9,10):
        a=np.argsort(old())
        def risk(k):
            b=y[k]
            s=np.concatenate([np.zeros_like(b[:,:1]),b.cumsum(1)],1)
            if n==0:
                return s[:,1:].var(1)
            return ((np.roll(s[:,1:],-n,axis=1)-s[:,1:])**2).mean(1)
        for _ in range(60):
            costs=risk(a[perm])
            pos=costs.argmin()
            if costs[pos]>=risk(a[None])[0]-1.e-16:
                break
            a=a[perm[pos]]
        ans.append(a.argsort())
    unique={}
    for p in ans:
        assert np.array_equal(np.sort(p),np.arange(20))
        key=tuple((p-p[0])%20)
        twin=tuple((p[0]-p)%20)
        unique.setdefault(min(key,twin),p)
    return np.stack(list(unique.values()))


def labels():
    bounds=np.asarray([(0,a,b,c,20) for a,b,c in combinations(range(1,20),3)])
    n=bounds[:,1:]-bounds[:,:-1]
    assert n.shape==(969,4)
    return n


def covariance(perms,counts):
    """Sum conditional shifted second moments. Include the 5/n multiplier on both axes."""
    m=weights()
    centered=m-m.mean()
    w=centered[perms.argsort(1)]
    d=np.concatenate([np.zeros_like(w[:,:1]),w.cumsum(1)],1)[:,:20]
    edges=(np.cumsum(counts,axis=1)[:,:,None]+np.arange(20))%20
    slopes=d[:,edges]
    delta=slopes-np.roll(slopes,1,axis=2)
    delta*=5./counts[None,:,:,None]
    gram=(delta@delta.swapaxes(-1,-2))/20
    return gram.transpose(1,0,2,3).copy()


@lru_cache(maxsize=3)
def bank(dev):
    menu=design()
    n=labels()
    code=(n[:,0]*18+n[:,1])*18+n[:,2]
    lookup=np.full(18**3,-1,dtype=np.int64)
    lookup[code]=np.arange(len(n))
    data=covariance(menu,n).reshape(len(n),len(menu),16)
    return tuple(torch.from_numpy(x).to(dev) for x in (lookup,menu,data))


@torch.no_grad()
def select(q,n):
    """For independent uniform shifts minimize frozen actor m20 trace within the menu."""
    assert n.ndim==2 and n.shape[1]==4 and q.shape==(len(n),4,4)
    assert q.dtype==torch.float64 and n.dtype==torch.long and n.device==q.device
    torch._assert_async(((n>0)&(n<=17)).all(),'count range')
    torch._assert_async((n.sum(1)==20).all(),'count sum')
    lookup,menu,data=bank(q.device)
    ind=lookup[(n[:,0]*18+n[:,1])*18+n[:,2]]
    torch._assert_async((ind>=0).all(),'lookup')
    loss=torch.bmm(data[ind],q.reshape(len(q),16,1)).squeeze(2)
    best=loss.argmin(dim=1)
    return menu[best],loss[:,0],loss.min(dim=1).values,best


@torch.no_grad()
def realize(n,perms,offset):
    assert perms.shape==(len(n),20) and offset.shape==(len(n),1)
    return torch.searchsorted(n.cumsum(1),(offset+perms)%20,right=True)
