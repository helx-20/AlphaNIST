"""Matched random draws at full one-, two- and four-pool size, executable with two devices."""
import torch
from global_quota import layout,quota,weights,check_optimal
from prefix_order import layout as prefix
from strata_order import sorted_order

ARMS=('same','single','gsza','equal','double','gdza','gqna','gqza')
POOL=(1,1,1,2,2,2,4,4)


def actual(ids,w,d):
    n=len(w)
    assert ids.shape==(20,n//d) and w.shape==(n,)
    hits=torch.zeros(n,device=ids.device,dtype=torch.long)
    hits.scatter_add_(0,ids.flatten(),torch.ones_like(ids).flatten())
    torch._assert_async(((hits>=1)&(hits<=20)).all(),'invalid exposure')
    rows=ids.sort(1).values
    torch._assert_async((rows[:,1:]>rows[:,:-1]).all(),'duplicate within batch')
    err=(hits*w.double()*(d/20.)-1).abs().max()
    torch._assert_async(err<=1.e-7,'weight')
    return hits,err


def book(collected,seed):
    assert 1<=seed<2**32-32 and len(collected)==4
    left=collected[0][0]
    n=len(left)
    assert n>0 and n%16==0
    assert all(x.ndim==1 and len(x)==n and x.device==left.device for group in collected for x in group)
    weight=torch.ones_like(left)
    dev=left.device
    def stream(i):
        return torch.Generator(device=dev).manual_seed(seed+i)
    def perm(i):
        return torch.randperm(n,device=dev,generator=stream(i))
    table={'same':(perm(0).reshape(4,-1).repeat(5,1),weight.float())}
    def put(k,j,nums,d,fmt,order,shift):
        ids=fmt(nums,order,shift,d)
        w=weights(weight,nums,d)[0].float()
        if j==0:table[k]=(ids,w)
        else:
            head,prior=table[k]
            table[k]=(torch.cat((head,j*n+ids),dim=1),torch.cat((prior,w)))
    for j,(energy,sigma,mu) in enumerate(collected):
        assert energy.dtype==torch.float64
        torch._assert_async((torch.isfinite(energy)&torch.isfinite(sigma)&torch.isfinite(mu)&(energy>=0.)).all(),'invalid')
        order=perm(1+3*j)
        shift=torch.randint(20,(),generator=stream(2+3*j),device=dev)
        for pools,randomized,ordered in [(1,'single','gsza'),(2,'double','gdza'),(4,'gqna','gqza')]:
            if j>=pools:continue
            d=pools*4
            if pools==2:put('equal',j,perm(3+3*j)%2+2,d,layout,order,shift)
            counts=quota(energy,d)
            check_optimal(energy,counts)
            put(randomized,j,counts,d,prefix if pools==1 else layout,order,shift)
            part=sorted_order(counts,order,sigma,None if pools==1 else mu)
            put(ordered,j,counts,d,layout,part,shift)
    assert tuple(table)==ARMS
    seen=[]
    for k,m in zip(ARMS,POOL,strict=True):
        ids,w=table[k]
        assert len(w)==n*m and ids.shape==(20,n//4)
        hits,err=actual(ids,w,4*m)
        for j in range(m):
            torch._assert_async(((ids[:,j*n//(4*m):(j+1)*n//(4*m)]//n)==j).all(),'pieces')
        if k=='same':torch._assert_async((hits==5).all(),'same')
        if k=='equal':torch._assert_async(((hits==2)|(hits==3)).all(),'even')
        if k in ('single','double','gqna'):held=hits
        if k in ('gsza','gdza','gqza'):torch._assert_async((hits==held).all(),'matched')
        seen.append(torch.stack((hits.min().double(),hits.max().double(),err)))
    return table,torch.stack(seen)
