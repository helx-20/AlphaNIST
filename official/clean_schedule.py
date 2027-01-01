"""Six coupled minibatch schedules. Each uses the same order within a replication."""
import itertools
import torch
from clean_four import probabilities,draw,measure
from clean_twenty import allocate,schedule
from clean_orders import select,realize

ARMS=('same','fresh','four','mix','phase','minimum')


def permutation(n,device,generator):
    """One independent Fisher-Yates permutation of 20 positions per quartet."""
    row=torch.arange(n,device=device)
    a=torch.arange(20,device=device).expand(n,20).clone()
    for i in range(19,0,-1):
        j=torch.randint(i+1,(n,),device=device,generator=generator)
        a[:,i],a[row,j]=a[row,j],a[:,i].clone()
    return a


def arrange(q,mass,order,seed):
    assert q.shape==(len(order)//4,4,4) and q.dtype==mass.dtype==torch.float64
    assert mass.shape==order.shape and len(order)%4==0
    dev=order.device
    def stream(i=0):
        return torch.Generator(device=dev).manual_seed(seed+i)
    groups=order.reshape(4,-1).T.contiguous()
    base=torch.arange(4,device=dev).expand(len(groups),4)
    v=q.diagonal(dim1=1,dim2=2).clamp_min(0)
    n=allocate(v)
    p=probabilities(v.sqrt())
    first=draw(p,stream())
    offset=torch.randint(20,(len(groups),1),device=dev,generator=stream())
    pos,old,new,ix=select(q,n)
    local=schedule(n,offset)
    optimal=realize(n,pos,offset)
    mixed=local.gather(1,permutation(len(groups),dev,stream(1)))
    perms=torch.tensor(list(itertools.permutations(range(4))),device=dev)
    fresh=perms[torch.randint(24,(len(groups),4),device=dev,generator=stream(2))]
    batches={'same':base.repeat(1,5),'fresh':torch.cat((base,fresh.flatten(1)),1),
             'four':first.repeat(1,5),'mix':mixed,'phase':local,'minimum':optimal}
    book={}
    for key,z in batches.items():
        assert z.shape==(len(groups),20)
        if key!='four':
            hist=torch.zeros_like(n).scatter_add_(1,z,torch.ones_like(z))
            should=torch.full_like(n,5) if key in ('same','fresh') else n
            torch._assert_async((hist==should).all(),'ticket mismatch')
        ids=groups.gather(1,z).T.contiguous()
        w=torch.empty_like(mass)
        if key in ('same','fresh'):
            w=mass
        elif key=='four':
            w[groups]=mass[groups]/(4*p)
        else:
            w[groups]=mass[groups]*5/n
        torch._assert_async(((w>0)&torch.isfinite(w)).all(),'invalid multiplier')
        if key!='four':
            err=(w.float().double()[groups]*hist/5.-mass[groups]).abs()
            torch._assert_async((err<=1.e-7*mass[groups]).all(),'invalid mass')
        book[key]=(ids,w.float())
    assert tuple(book)==ARMS
    scale=len(groups)**2
    torch._assert_async((new<=old+1.e-10).all(),'unsuitable order')
    return book,torch.stack((old.sum()/scale,new.sum()/scale,(ix>0).double().mean()))


@torch.no_grad()
def from_rollout(alg,mass,seed):
    n=mass.numel()
    assert mass.shape==(32,4096) and mass.is_floating_point()
    assert 0<seed<2**32
    order=torch.randperm(n,device=mass.device,generator=torch.Generator(device=mass.device).manual_seed(seed))
    w=mass.flatten().double()
    groups=order.reshape(4,-1).T.contiguous()
    q=measure(alg.actor,alg.storage,groups,w,alg.entropy_coef)
    return arrange(q,w,order,seed+4)


def generator(st,ids,w):
    fields=dict(observations=st.observations,actions=st.actions,values=st.values,
                advantages=st.advantages,returns=st.returns,old_actions_log_prob=st.actions_log_prob)
    flat={name:x.flatten(0,1) for name,x in fields.items()}
    params=[x.flatten(0,1) for x in st.distribution_params]
    assert w.shape==(ids.numel()//5,) and ids.shape==(20,len(w)//4)
    def batches(num_mini_batches,num_epochs):
        assert num_mini_batches==4 and num_epochs==5
        for sel in ids.unbind(0):
            b=st.Batch(**{name:x[sel] for name,x in flat.items()},
                       old_distribution_params=tuple(x[sel] for x in params))
            b.loss_weight=w[sel]
            yield b
    return batches
