"""Paired small-vs-doubled pools. All methods keep each rank's minibatch size fixed."""
import torch
from global_quota import layout,quota,weights,check_optimal
from prefix_order import layout as prefix

ARMS=('same','single','equal','double','prefix')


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


def book(left,right,seed):
    assert left.ndim==1 and left.dtype==right.dtype==torch.float64
    assert right.shape==left.shape and right.device==left.device
    n=len(left)
    assert n%8==0 and n>0 and 1<=seed<2**32
    torch._assert_async(torch.isfinite(left+right).all()&((left>=0)&(right>=0)).all(),'invalid energy')
    dev=left.device
    weight=torch.ones_like(left)
    def stream(i):
        return torch.Generator(device=dev).manual_seed(seed+i)
    def perm(i):
        return torch.randperm(n,device=dev,generator=stream(i))
    first=perm(0).reshape(4,-1).repeat(5,1)
    table={'same':(first,weight.float())}
    seen=[]
    for j,energy in enumerate((left,right)):
        order=perm(1+3*j)
        shift=torch.randint(20,(),generator=stream(2+3*j),device=dev)
        if j==0:
            c=quota(energy,4)
            check_optimal(energy,c)
            table['single']=(layout(c,order,shift,4),weights(weight,c,4)[0].float())
        even=perm(3+3*j)%2+2
        cnt=quota(energy,8)
        check_optimal(energy,cnt)
        for name,nums,timing in [('equal',even,layout),('double',cnt,layout),('prefix',cnt,prefix)]:
            ids=timing(nums,order,shift,8)
            w=weights(weight,nums,8)[0].float()
            if j==0:
                table[name]=(ids,w)
            else:
                a,b=table[name]
                table[name]=(torch.cat((a,n+ids),dim=1),torch.cat((b,w)))
    assert tuple(table)==ARMS
    for name,(ids,w) in table.items():
        hits,err=actual(ids,w,4 if len(w)==n else 8)
        if len(w)==2*n:
            torch._assert_async(((ids<n).sum(1)==n//8).all(),'split')
        if name=='equal':torch._assert_async(((hits==2)|(hits==3)).all(),'allocation')
        if name=='double':doubled=hits
        if name=='prefix':torch._assert_async((hits==doubled).all(),'counts')
        seen.append(torch.stack((hits.min().double(),hits.max().double(),err)))
    return table,torch.stack(seen)
