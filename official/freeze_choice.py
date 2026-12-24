"""Global two-way candidate. Donors are four low-score lanes with no copy ancestry."""
import torch


def choose(method,task,age,lineage,rank,pfail,origin,rng):
    from pool_split import plan
    from light_split import Plan
    if method=='current':
        return plan(task,age,lineage,rank,rng,quota=50)
    assert method in ('binary','weighted')
    # No per-task quotas. The binary ablation keeps the old source ordering,
    # eligibility and the same number of source states as the default rule.
    eligible=torch.where((age>0)&((lineage==1)|(lineage==.5)))[0]
    score=rank
    if method=='weighted':
        p=pfail.double()
        score=(origin.double()*lineage).square()*p*(1-p)
    ranked=eligible[score[eligible].argsort(descending=True,stable=True)]
    limit=len(ranked)//50
    low=ranked[limit:].flip(0)
    low=low[lineage[low]==1]
    n=min(limit,len(low)//4)
    src=ranked[:n]
    owner=torch.arange(n,device=age.device)
    groups=low[:4*n].view(n,4)
    drop=torch.randint(4,(n,1),generator=rng,device=age.device)
    rows=groups.gather(1,(drop+torch.arange(4,device=age.device))%4)
    return Plan(src,torch.full_like(src,2),owner,rows[:,0],rows[:,1:],(),drop.flatten())
