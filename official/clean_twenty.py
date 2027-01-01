"""Integer quotas over the original 20 PPO minibatches. Never alter the trajectory."""
import os
import torch
from clean_four import measure,accounting


def allocate(square):
    """Exact separable convex allocation. Four positive counts sum to twenty."""
    assert square.ndim==2 and square.shape[1]==4
    x=square.double()
    torch._assert_async((torch.isfinite(x)&(x>=0)).all(),'norm squares')
    total=x.amax(1,keepdim=True)
    x=torch.where(total>0,x,torch.ones_like(x))
    x=x/x.amax(1,keepdim=True)
    # The j-th extra place earns x/(j*(j+1)). Strictly decreasing for x>0.
    # No zero-valued place is used unless all four contributions vanish.
    j=torch.arange(1,17,device=x.device,dtype=x.dtype)
    gain=x[:,:,None]/(j*(j+1))
    ix=gain.flatten(1).topk(16,dim=1,sorted=False).indices//16
    counts=torch.ones_like(x,dtype=torch.long)
    counts.scatter_add_(1,ix,torch.ones_like(ix))
    torch._assert_async(((counts.sum(1)==20)&(counts.min(1).values>=1)).all(),'bad counts')
    return counts


def schedule(counts,offset):
    """One independent uniform offset per quartet, with five evenly spread passes."""
    assert counts.ndim==2 and counts.shape[1]==4 and offset.shape==(len(counts),1)
    assert counts.dtype==offset.dtype==torch.long
    torch._assert_async(((offset>=0)&(offset<20)).all(),'wrong offset')
    j=torch.arange(20,device=offset.device)
    # 0,10,5,15 within every epoch; across epochs the residues are 0,2,4,1,3.
    phase=(2*(j//4))%5+10*(j%2)+5*((j%4)//2)
    points=(offset+phase)%20
    idx=torch.searchsorted(counts.cumsum(1),points,right=True)
    actual=torch.zeros_like(counts).scatter_add_(1,idx,torch.ones_like(idx))
    torch._assert_async((actual==counts).all(),'quota mismatch')
    return idx


def organize(drawer,order,w):
    assert os.environ['CLEAN_METHOD'] in ('rows','both','turn')
    assert w.shape==order.shape and w.dtype==torch.float64 and len(w)%4==0
    groups=order.reshape(4,-1).T.contiguous()
    q=measure(drawer.alg.actor,drawer.st,groups,w,drawer.alg.entropy_coef)
    counts=allocate(q.diagonal(dim1=1,dim2=2).clamp_min(0))
    p=counts.double()/20.
    offset=torch.randint(20,(len(groups),1),device=order.device,generator=drawer.gen)
    local=schedule(counts,offset)
    summary=accounting(q,p,local[:,:4])
    full=groups.gather(1,local).T.contiguous().flatten()
    n=torch.empty_like(order)
    n[groups]=counts
    actual=torch.zeros_like(order).scatter_add_(0,full,torch.ones_like(full))
    torch._assert_async((actual==n).all(),'indices changed in assembly')
    normalized=w*5./n
    discrepancy=(actual.double()*normalized.float().double()/5.-w).abs()
    torch._assert_async((discrepancy<=1.e-7*w).all(),'round-off in aggregate weights')
    failed=drawer.failed.flatten()
    def histogram(select):
        # Avoid a dynamic array length or device synchronization in training.
        return n.new_zeros(18).scatter_add_(0,n,select.long())[1:]
    extra=torch.cat((histogram(n>0).double(),histogram(failed).double(),
        torch.stack((discrepancy.max(),summary[0],summary[1],summary[2]))))
    if not hasattr(drawer,'all_passes'):
        drawer.all_passes=[]
        drawer.ledger=[]
    drawer.all_passes.append(extra)
    drawer.ledger.append(summary)
    u=len(drawer.ledger)
    if u==1 or u%50==0:
        print('CLEAN_TWENTY',drawer.seed,u,summary.tolist(),float(discrepancy.max()),flush=True)
    return full,normalized
