"""Each of 20 batches has exactly N/d rows. No row can occur twice in one batch."""
import torch

STEPS=20
# Actual update order, as in clean_twenty.schedule.
CYCLE=tuple((2*(j//4))%5+10*(j%2)+5*((j%4)//2) for j in range(STEPS))
assert sorted(CYCLE)==list(range(STEPS))


def quota(squared,d):
    """Minimize sum_i squared[i] / n[i], subject to 1<=n<=20 and sum n=N*20/d."""
    assert squared.ndim==1 and d in (4,8) and len(squared)>0 and len(squared)%d==0
    value=squared.double()
    torch._assert_async(((value>=0)&torch.isfinite(value)).all(),'invalid energy')
    total=value.amax()
    value=torch.where(total>0,value,torch.ones_like(value))
    value=value/value.amax()
    j=torch.arange(1,STEPS,dtype=torch.float64,device=value.device)
    k=len(value)*STEPS//d-len(value)
    delta=value[:,None]/(j*(j+1))
    idx=delta.flatten().topk(k,sorted=False).indices//(STEPS-1)
    count=torch.ones_like(squared,dtype=torch.long)
    count.scatter_add_(0,idx,torch.ones_like(idx))
    torch._assert_async(((count>=1)&(count<=STEPS)).all()&(count.sum()==k+len(value)),'quota')
    return count


def check_optimal(squared,count):
    """Marginal price certificate. No transfer of a single place can improve the proxy."""
    a=squared.double()
    c=count.double()
    best=torch.where(c<STEPS,a/(c*(c+1)),0.).max()
    least=torch.where(c>1,a/(c*(c-1)),torch.inf).min()
    torch._assert_async(best<=least*(1.+1.e-12)+1.e-290,'quota suboptimal')
    return torch.stack([best,least])


def layout(count,order,offset,d):
    assert d in (4,8) and count.ndim==1 and order.shape==count.shape and offset.ndim==0
    assert count.dtype==order.dtype==offset.dtype==torch.long and len(order)%d==0
    torch._assert_async((offset>=0)&(offset<STEPS),'offset')
    # Conditional on the counts, a fresh uniform permutation induces independent within-bin orders.
    rows=order[torch.argsort(count[order],stable=True)]
    seq=torch.repeat_interleave(rows,count[rows],output_size=len(order)*STEPS//d)
    shift=(torch.tensor(CYCLE,device=order.device)+offset)%STEPS
    batches=seq.view(-1,STEPS).T.index_select(0,shift)
    # Consecutive tickets of each row occupy at most one full cycle, so its column indices differ.
    actual=torch.zeros_like(count)
    actual.scatter_add_(0,batches.flatten(),torch.ones_like(batches).flatten())
    torch._assert_async((actual==count).all(),'ticket coverage')
    return batches


def weights(w,c,d):
    assert w.dtype==torch.float64 and w.shape==c.shape
    expanded=w*(STEPS/d)/c
    diff=(expanded.float().double()*c*(d/STEPS)-w).abs()
    torch._assert_async(((w>0)&(diff<=1.e-7*w)).all(),'incorrect exposure correction')
    return expanded,diff.max()


def profiles(device):
    """Coefficients of selected gradients in a prefix mean or uncorrected Adam first moment."""
    j=torch.arange(STEPS,device=device)
    rows=[(j<l).double()/l for l in (1,4,10,20)]
    rows.append(.1*.9**(19.-j.double()))
    return torch.stack(rows)


def budget(count,squared):
    """Upper bound per N^2 over independent class permutations and a common cyclic offset.

    For each quota c let m be the class size. At fixed offset a row at position i has centered
    coefficient z_i=20/c * sum_{t assigned to i} b_t - sum b. The random permutation term has
    multiplier sum((z-mean(z))^2)/(m-1) on the within-class energy. The remaining class means
    have unknown directions. Bound their norm by the triangle and Cauchy inequalities.
    """
    assert count.shape==squared.shape and count.ndim==1 and count.dtype==torch.long
    dev=count.device
    bins=torch.zeros(STEPS+1,dtype=torch.long,device=dev).scatter_add_(0,count,torch.ones_like(count))[1:]
    energy=torch.zeros(STEPS+1,dtype=torch.float64,device=dev).scatter_add_(0,count,squared.double())[1:]
    c=torch.arange(1,STEPS+1,device=dev)
    a=torch.arange(STEPS,device=dev)
    # At most 20 different per-row phases per class, including the short last cycle.
    multiplicity=(bins[:,None]+STEPS-1-a)//STEPS
    left=(bins*c).cumsum(0)-bins*c
    pos=(left[:,None]+a*c[:,None])%STEPS
    turn=(torch.tensor(CYCLE,device=dev)[None,:]+a[:,None])%STEPS
    hits=(turn[None,None,:,:]-pos[:,:,None,None])%STEPS<c[:,None,None,None]
    b=profiles(dev)
    val=(hits.double()@b.T)*(STEPS/c.double()[:,None,None,None])-b.sum(1)
    # val[c-1,r,k,t], quota class, index modulo 20, random offset, statistic.
    m=multiplicity.double()[:,:,None,None]
    n=bins.double().clamp_min(1)[:,None,None]
    mu=(val*m).sum(1)/n
    price=((val-mu[:,None,:,:]).square()*m).sum(1)/(n-1.).clamp_min(1)
    looser=(price*energy[:,None,None]).sum(0)
    mean_cap=(mu.abs()*(energy[:,None,None]*n).sqrt()).sum(0).square()
    return (looser+mean_cap).mean(0)/(len(count)**2)


def benchmark(gram,d):
    """One uniform subbatch variance bracket from exact arbitrary quartets, ungrouped reference."""
    n=len(gram)*4
    v=gram.diagonal(dim1=1,dim2=2).sum()
    # ||sum g||^2 <= N/4 * sum_quartets ||sum g in quartet||^2.
    low=(v-gram.sum()/4.).clamp_min(0.)
    return torch.stack([low,v])*(d-1)/(n*(n-1))


def metrics(gram,count,d):
    v=gram.diagonal(dim1=1,dim2=2).flatten()
    assert count.shape==v.shape and gram.shape==(len(v)//4,4,4) and gram.dtype==torch.float64
    assert len(v)%d==0
    price=check_optimal(v,count)
    proxy=(v*(STEPS/count.double()-1.)).sum()/(len(v)**2)
    stable=count==STEPS
    totals=torch.stack([v.sum(),(v*stable).sum(),stable.double().sum(),proxy])
    return torch.cat([benchmark(gram,d),budget(count,v),totals,price])
