"""Equal quota blocks with prefix discrepancy < 1 and optimized frozen Adam first moment.

The final incomplete block stays on the previous cyclic schedule. Integer
arithmetic chooses the pattern once on the CPU, independently of all samples.
"""
from functools import lru_cache
import numpy as np
import torch
from global_quota import CYCLE,profiles,check_optimal,benchmark


def regular(c):
    assert isinstance(c,int) and 1<=c<=20
    # Exact Adam weights in units of 10^-20. Multiplication by 20/c is common to all rows.
    b=[9**(19-j)*10**j for j in range(20)]
    n=np.arange(20,dtype=np.int64)
    a=(n[:,None]+(n+1)*c)//20-(n[:,None]+n*c)//20
    t,u=np.triu_indices(20,1)
    band=((t[:,None]<=n)&(n<u[:,None])).astype(int)
    lo=(n+1)*c//20
    hi=((n+1)*c+19)//20
    for _ in range(1000):
        s=a.cumsum(1)
        assert ((lo<=s)&(s<=hi)).all()
        late=(a[:,t]==1)&(a[:,u]==0)&(((s==lo)@band.T)==0)
        early=(a[:,t]==0)&(a[:,u]==1)&(((s==hi)@band.T)==0)
        z=[sum(b[h] for h in range(20) if row[h]) for row in a]
        best=0
        # Choose the largest strict decrease in the exact sum of squares.
        for k in np.flatnonzero(late.any(0)&early.any(0)):
            i=min(np.flatnonzero(late[:,k]),key=z.__getitem__)
            j=max(np.flatnonzero(early[:,k]),key=z.__getitem__)
            delta=b[u[k]]-b[t[k]]
            gain=2*delta*(z[j]-z[i]-delta)
            if gain>best:
                best=gain
                move=i,j,t[k],u[k]
        if not best:break
        i,j,k,l=move
        a[i,k]=a[j,l]=0
        a[i,l]=a[j,k]=1
    else:raise AssertionError('balance did not converge')
    assert (a.sum(0)==c).all() and (a.sum(1)==c).all()
    return a


@lru_cache(None)
def bank(device):
    masks=np.stack([regular(c) for c in range(1,21)])
    # [quota-1, update, occurrence rank] -> row offset in its complete block.
    which=np.argsort(-masks.transpose(0,2,1),axis=-1,kind='stable')
    return torch.tensor(which,dtype=torch.long,device=device),torch.tensor(masks,dtype=torch.float64,device=device)


def bins(count):
    return torch.zeros(21,dtype=torch.long,device=count.device).scatter_add_(0,count,torch.ones_like(count))


def layout(count,order,offset,d):
    assert d in (4,8) and count.ndim==1 and order.shape==count.shape and offset.ndim==0
    assert count.dtype==order.dtype==offset.dtype==torch.long and len(order)%d==0
    torch._assert_async((offset>=0)&(offset<20),'offset')
    n=len(count)
    x=order[torch.argsort(count[order],stable=True)]
    q=count[x]
    size=bins(count)
    at=size.cumsum(0)-size
    start=(size*torch.arange(21,device=q.device)).cumsum(0)-size*torch.arange(21,device=q.device)
    clock=torch.arange(20,device=q.device)[:,None]
    col=((torch.tensor(CYCLE,device=q.device)+offset)%20)[:,None]
    # An old row position and its ticket in the flat, quota-sorted list.
    row=torch.repeat_interleave(torch.arange(n,device=q.device),q,output_size=n*20//d)
    step=col+20*torch.arange(n//d,device=q.device)[None,:]
    old=row[step]
    c=q[old]
    group=(old-at[c])//20
    left=at[c]+20*group
    full=(group+1)*20<=size[c]
    k=(step-start[c]-20*group*c)//20
    which,_=bank(q.device)
    fresh=left+(which[c-1,clock,k]+offset)%20
    result=x[torch.where(full,fresh,old)]
    check=torch.zeros_like(count)
    check.scatter_add_(0,result.flatten(),torch.ones_like(result.flatten()))
    torch._assert_async((check==count).all(),'coverage')
    return result


def prices(size,dev):
    """Exact multipliers on within-class centered energy plus class means.
    Both schedules have the very same class means for every common offset.
    """
    c=torch.arange(1,21,device=dev)
    j=torch.arange(20,device=dev)
    left=(size*c).cumsum(0)-size*c
    pos=(left[:,None]+j*c[:,None])%20
    col=(torch.tensor(CYCLE,device=dev)[None,:]+j[:,None])%20
    selected=(col[None,None,:,:]-pos[:,:,None,None])%20<c[:,None,None,None]
    b=profiles(dev)
    z=selected.double()@b.T*(20/c.double()[:,None,None,None])-b.sum(1)
    _,masks=bank(dev)
    r=(masks@b.T)*(20/c.double()[:,None,None])-b.sum(1)
    blocks=(size//20).double()[:,None,None]
    tail=(j[None,:]<(size%20)[:,None]).double()[:,:,None,None]
    n=size.double().clamp_min(1)[:,None,None]
    # Full blocks have exactly zero mean mismatch analytically.
    mu=(tail*z).sum(1)/n
    tail_ss=((z-mu[:,None]).square()*tail).sum(1)
    whole_ss=blocks*(r.square().sum(1)[:,None,:]+20*mu.square())
    prev_ss=blocks*(z.square().sum(1)+20*mu.square())
    den=(n-1).clamp_min(1)
    old,new=(tail_ss+prev_ss)/den,(tail_ss+whole_ss)/den
    torch._assert_async((new.mean(1)<=old.mean(1)+1.e-11).all(),'variance multiplier')
    return mu,old,new


def bounds(size,energy):
    mu,old,new=prices(size,size.device)
    means=(mu.abs()*(energy*size).sqrt()[:,None,None]).sum(0).square()
    return torch.stack([((x*energy[:,None,None]).sum(0)+means).mean(0) for x in (old,new)])


def budget(count,squared):
    qty=bins(count)[1:]
    energy=torch.zeros(21,dtype=torch.float64,device=count.device).scatter_add_(0,count,squared.double())[1:]
    return bounds(qty,energy)[1]/(len(count)**2)


def metrics(gram,count,d):
    v=gram.diagonal(dim1=1,dim2=2).flatten()
    assert count.shape==v.shape and gram.shape==(len(v)//4,4,4) and gram.dtype==torch.float64
    assert len(v)%d==0
    price=check_optimal(v,count)
    proxy=(v*(20/count.double()-1.)).sum()/(len(v)**2)
    stable=count==20
    totals=torch.stack([v.sum(),(v*stable).sum(),stable.double().sum(),proxy])
    return torch.cat([benchmark(gram,d),budget(count,v),totals,price])
