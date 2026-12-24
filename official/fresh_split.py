"""Compare two ways of making room for a copy, with identical source budgets."""
import torch
from light_split import Plan


def allocate(method,age,lineage,score,rng):
    """Pick sources without using any just-drawn state, including in a tie."""
    assert method in ('roulette','fresh') and score.shape==age.shape==lineage.shape
    assert age.ndim==1 and torch.isfinite(score).all()
    # Do not re-split a child. Renewal lanes cannot be sources or roulette donors.
    live=torch.where((age>0)&(lineage==1))[0]
    renewed=torch.where(age==0)[0]
    ranked=live[score[live].argsort(descending=True,stable=True)]
    wish=min(20,len(live)//5)
    n=min(wish,len(renewed)//2)
    src=ranked[:n]
    dev=age.device
    ids=torch.arange(n,device=dev)
    if method=='fresh':
        order=torch.randperm(len(renewed),device=dev,generator=rng)
        dst=renewed[order[:n]]
        retain=ids.new_empty((n,0))
        choice=order[:n]
    else:
        pool=ranked.flip(0)[:4*n].reshape(n,4)
        choice=torch.randint(4,(n,),device=dev,generator=rng)
        cols=(choice[:,None]+torch.arange(4,device=dev))%4
        roll=pool.gather(1,cols)
        dst=roll[:,0]
        retain=roll[:,1:]
    p=Plan(src,torch.full_like(src,2),ids,dst,retain,(),choice)
    return p,(len(live),len(renewed),wish,n)


def check_fresh(storage,dst,t):
    """At local step zero the previous rollout is sealed. Never write an extra bootstrap."""
    assert storage.step==t and 0<=t<32
    if t:
        torch._assert_async((storage.dones[t-1,dst,0]==1).all(),'a destination is still live')
        return storage.rewards[t-1,dst,0].clone()
    return None


def check_reward(storage,dst,t,rewards):
    if t:
        torch._assert_async((storage.rewards[t-1,dst,0]==rewards).all(),'reward changed')
        torch._assert_async((storage.dones[t-1,dst,0]==1).all(),'terminal changed')
    else:
        assert rewards is None


def rank_failure(prob,origin):
    p=prob[:,1:].sum(1).clamp(0.,1.).double()
    return origin.double().square()*p*(1.-p)
