"""Form shuffled blocks of 20, preserving counts and the entire trailing partial block."""
import torch


def keys(count,perm,K=20):
    """perm is independent of count. Bulk membership is independent of order conditional on its complement."""
    n=len(perm)
    assert perm.shape==count.shape==(n,) and n>0 and min(perm.ndim,count.ndim)==1
    assert perm.dtype==count.dtype==torch.long
    x=torch.arange(n,device=count.device)
    base=perm[count[perm].argsort(stable=True)]
    c=count[base]
    start=torch.where((x==0)|(c!=c.roll(1)),x,0).cummax(0).values
    end=torch.where((x==n-1)|(c!=c.roll(-1)),x+1,n).flip(0).cummin(0).values.flip(0)
    nbulk=((end-start)//K)*K
    tail=x>=start+nbulk
    block=start+((x-start)//K)*K
    tail_by_row=torch.zeros_like(tail).scatter_(0,base,tail)
    return base,block,tail,tail_by_row,start


def sorted_order(count,perm,primary,secondary=None,*,K=20,tiles=32):
    """Within full blocks use input random ranks. Ties of the signal use deterministic row IDs."""
    assert primary.shape==count.shape and (secondary is None or secondary.shape==count.shape)
    base,block,tail,tail_by_row,start=keys(count,perm,K)
    g=2*count+tail_by_row.long()
    u=primary.argsort(stable=True)
    u=u[g[u].argsort(stable=True)]
    if secondary is not None:
        # One coarse tile contains at most 32 consecutive full blocks in primary-sorted order.
        # Give the remainder its own tile; it will be restored in its original order.
        tile=start+(block-start)//(tiles*K)*(tiles*K)
        t=2*tile+tail.long()
        v=secondary[u].argsort(stable=True)
        u=u[v[t[v].argsort(stable=True)]]
    deterministic=torch.where(tail,base,u)
    group=torch.zeros_like(count).scatter_(0,deterministic,block)
    out=base[group[base].argsort(stable=True)]
    torch._assert_async(((count[out]==count[base])&(~tail|(base==out))).all(),'coverage changed')
    return out


def signals(st,dist,beta):
    p=dist.std_param.detach()[3]
    lo,hi=dist.std_range
    a=st.advantages.detach().flatten()
    mean,std=(x.detach().flatten(0,1)[:,3] for x in st.distribution_params)
    eps=(st.actions.detach().flatten(0,1)[:,3]-mean)/std
    mean_score=-(a*eps)/std
    scale_score=-(a*(eps.square()-1.)+beta)/std*((p>=lo)&(p<=hi))
    torch._assert_async((torch.isfinite(scale_score)&torch.isfinite(mean_score)).all(),'invalid score')
    return scale_score,mean_score
