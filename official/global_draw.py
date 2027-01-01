"""Use R=2 or 4 full collectors, retaining 65,536 rows globally per minibatch."""
import torch
import torch.distributed as dist
from clean_four import measure
from global_quota import layout,quota,weights,metrics

N=4096*32


def organize(drawer,order,w,ranks):
    assert dist.is_initialized() and dist.get_world_size()==ranks==drawer.alg.gpu_world_size
    assert drawer.alg.num_learning_epochs==5 and drawer.alg.num_mini_batches==4
    assert ranks in (2,4)
    d=2*ranks
    assert order.shape==w.shape==(N,) and order.dtype==torch.long and w.dtype==torch.float64
    # Fix the probe order before the within-quota permutation. Its arbitrary quartets
    # only bound the without-replacement reference variance, not the new selection.
    g=torch.arange(N,device=w.device).view(-1,4)
    q=measure(drawer.alg.actor,drawer.st,g,w,drawer.alg.entropy_coef)
    value=q.diagonal(dim1=1,dim2=2).flatten().clamp_min(0.)
    count=quota(value,d)
    proof=metrics(q,count,d)
    shift=torch.randint(20,(),generator=drawer.gen,device=w.device)
    pick=layout(count,order,shift,d)
    assert pick.shape==(20,65536//ranks)
    norm,err=weights(w,count,d)
    failed=drawer.failed.flatten()
    def bins(v):
        return v.new_zeros(21).scatter_add_(0,count,v)[1:]
    h=torch.cat([bins(torch.ones_like(count)).double(),bins(failed.long()).double(),bins(value),
                 proof,torch.stack([err,shift.double()])])
    assert h.shape==(75,)
    torch._assert_async(torch.isfinite(h).all(),'bad global record')
    if not hasattr(drawer,'ledger'):
        drawer.ledger=[]
    drawer.ledger.append(h)
    u=len(drawer.ledger)
    if u==1 or u%50==0:
        print('CLEAN_GLOBAL',drawer.seed,u,ranks,65536//ranks,proof[:7].tolist(),float(err),flush=True)
    return pick.flatten(),norm
