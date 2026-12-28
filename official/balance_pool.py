"""Balanced partitions of whole rollout columns. Returns indices only."""
import itertools
import numpy as np
import torch

PERM=np.asarray(list(itertools.permutations(range(4))),dtype=np.int64)
COL=np.arange(4)


def staged(z,aux):
    """Centered GPU features. Each auxiliary column is standardized if nonconstant."""
    assert z.ndim==aux.ndim==2 and z.shape[0]==aux.shape[0] and z.shape[0]%4==0
    x=z.float()-z.float().mean(0)
    y=aux.double()-aux.double().mean(0)
    norm=y.square().sum(0).sqrt()
    ok=norm>1e-7
    assert ok.any() and x.norm()>0
    y=y[:,ok]/norm[ok]
    y=y*(x.double().norm()*(.03/y.shape[1])**.5)
    assert torch.isfinite(x).all() and torch.isfinite(y).all()
    return torch.cat((x,y.float()),1).contiguous(),x.shape[1]


def allocate(z,seed,sweeps=4):
    """Assign large columns first. Each update is a permutation or a pair swap."""
    assert z.dtype==np.float32 and z.ndim==2 and len(z)%4==0 and np.isfinite(z).all()
    n,d=len(z)//4,z.shape[1]
    assert n>0
    order=np.argsort(-np.einsum('ij,ij->i',z,z),kind='stable').reshape(n,4)
    pick=np.empty((4,n),np.int64)
    sums=np.zeros((4,d),np.float64)
    rng=np.random.default_rng(seed)
    for j,v in enumerate(order):
        cur=z[v].astype(np.float64)
        prod=np.einsum('id,jd->ij',sums,cur)
        choice=PERM[np.argmin(prod[COL,PERM].sum(1))]
        pick[:,j]=v[choice]
        sums+=cur[choice]
    init=float(np.square(sums).sum())
    for _ in range(sweeps):
        for a,b in rng.permutation(list(itertools.combinations(range(4),2))):
            ii,jj=pick[a],pick[b]
            for i,j in zip(rng.permutation(n),rng.permutation(n),strict=True):
                u,v=ii[i],jj[j]
                dx=z[u].astype(np.float64)-z[v]
                if dx@(sums[a]-sums[b])>dx@dx:
                    ii[i],jj[j]=v,u
                    sums[a]-=dx
                    sums[b]+=dx
    assert float(np.square(sums).sum())<=init*(1+1e-10)+1e-8
    assert np.array_equal(np.sort(pick.ravel()),np.arange(4*n))
    np.testing.assert_allclose(sums,z[pick].sum(1,dtype=np.float64),rtol=1e-8,atol=1e-6)
    rng.shuffle(pick,axis=0)
    for row in pick:
        rng.shuffle(row)
    return pick


def partitions(features,offset,seed):
    x=features.detach().cpu().contiguous().numpy()
    n=len(x)//4
    orders={'time':np.arange(n*4).reshape(4,n),
            'shuffle':np.random.default_rng(seed).permutation(4*n).reshape(4,n),
            'balance':allocate(x,seed+1)}
    scores={}
    for k,idx in orders.items():
        assert np.array_equal(np.sort(idx.ravel()),np.arange(4*n))
        a=np.stack([x[ids].sum(0,dtype=np.float64) for ids in idx])
        b=np.square(a-a.mean(0))
        scores[k]=[float(b[:,:offset].sum()),float(b[:,offset:].sum())]
    return orders,scores
