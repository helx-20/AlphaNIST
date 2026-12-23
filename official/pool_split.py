"""One score ranking per worker across all tasks. Run only with cross-task state transfer."""
import torch

from light_split import Plan


def plan(task,age,weight,score,generator,*,origin=None,quota=50):
    """Use task IDs only for reporting. Weights here describe branch ancestry."""
    assert quota in (50,100,200) and origin is None
    assert age.shape==weight.shape==score.shape==task.shape and age.ndim==1
    torch._assert_async(((score>=0)&(score<=1)&(task>=0)&(task<5)).all(),'invalid rank input')
    eligible=torch.where((age>0)&((weight==1)|(weight==.5)))[0]
    sizes=torch.bincount(task[eligible].long(),minlength=5).tolist()
    ranked=eligible[score[eligible].argsort(descending=True,stable=True)]
    n=len(ranked)
    low=ranked[n//quota:].flip(0)
    low=low[weight[low]==1]
    capacity=len(low)//4
    src=ranked[:min(n//quota,capacity)]
    seq=torch.arange(len(src),device=task.device)
    four=(seq<n//(quota*4))&(weight[src]==1)
    fan=torch.where(four&(four.long().cumsum(0)<=(capacity-len(src))//2),4,2)
    owner=seq.repeat_interleave(fan-1)
    groups=low[:4*len(owner)].view(-1,4)
    drop=torch.randint(4,(len(owner),1),generator=generator,device=task.device)
    rolled=groups.gather(1,(drop+torch.arange(4,device=task.device))%4)
    return Plan(src,fan,owner,rolled[:,0],rolled[:,1:],tuple(sizes),drop.flatten())


class Tickets:
    """Save inputs for an independent replay of each ranking and each displaced lane."""
    def __init__(self):
        self.ranks=[]
        self.moves=[]

    def record(self,tick,score,p):
        assert tick==8*(len(self.ranks)+1) and not score.requires_grad
        self.ranks.append(score.detach().clone())
        x=torch.stack((torch.full_like(p.dst,tick),p.src[p.owner],p.dst,*p.keep.T,p.drop),1)
        self.moves.append(x.int())

    def data(self,ticks):
        assert len(self.ranks)==(ticks-1)//8
        return dict(scores=torch.stack(self.ranks).cpu(),moves=torch.cat(self.moves).cpu(),
                    fields=['tick','source','dest','keep1','keep2','keep3','draw'])
