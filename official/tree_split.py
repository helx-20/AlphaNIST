"""Repeatable within-task branching with exact mass conservation."""
from typing import NamedTuple
from pathlib import Path
import torch
import torch.distributed as dist

WEIGHTS=(1/16,1/8,1/4,1/2,1.,2.)
FIELDS=('tick','task','age','weight','parent','group','role','tier','score','dropped_age','dropped_score')


class Plan(NamedTuple):
    src: torch.Tensor        # one row per split event
    tier: torch.Tensor       # desired number of descendants including the source
    fan: torch.Tensor        # realized number after the weight and capacity limits
    owner: torch.Tensor      # source row for each additional copy
    dst: torch.Tensor        # one overwritten unit-weight lane per copy
    keep: torch.Tensor       # randomly retained partner, weight 2


def equal_pairs(pool,ratio,score):
    """Retain equal-reset-weight pairs in increasing order of their higher risk."""
    if not len(pool):
        return pool
    ids=pool[ratio[pool].argsort(stable=True)]
    w=ratio[ids]
    # The pool already runs from low to high score. Pair neighbors within
    # each exact p/q stratum and leave an unmatched last entry untouched.
    ix=torch.arange(len(ids),device=pool.device)
    begin=torch.ones_like(ix,dtype=torch.bool)
    begin[1:]=w[1:]!=w[:-1]
    local=ix-torch.where(begin,ix,0).cummax(0).values
    left=ix[:-1][(local[:-1]%2==0)&~begin[1:]]
    paired=torch.stack((ids[left],ids[left+1]),1)
    return paired[score[paired[:,1]].argsort(stable=True)].flatten()


def plan(task,age,weight,score,generator,*,origin=None):
    """Rank active high candidates locally, with at most sixteen leaves per root."""
    torch._assert_async((torch.isfinite(score) & (score>=0) & (score<=1)).all(),'invalid risk')
    eligible=(age>0)&(weight>WEIGHTS[0])&(weight<=1)
    groups=[]
    for t in range(5):
        ids=torch.where(eligible & (task==t))[0]
        n=len(ids)
        ranked=ids[score[ids].argsort(descending=True,stable=True)]
        high=ranked[:n//10]
        a=torch.arange(len(high),device=task.device)
        tier=torch.where(a<n//100,8,torch.where(a<3*n//100,4,2)).long()
        # No previously split prefix can be discarded. Only low-scoring,
        # untreated unit lanes supply capacity. The higher score gets priority.
        rest=ranked[len(high):].flip(0)
        pool=rest[weight[rest]==1]
        if origin is not None:
            pool=equal_pairs(pool,origin,score)
        demand=torch.minimum(tier,(16*weight[high]).long())-1
        room=len(pool)//2-(demand.cumsum(0)-demand)
        cap=torch.minimum(demand,room)
        fan=torch.where(cap>=7,8,torch.where(cap>=3,4,torch.where(cap>=1,2,1))).long()
        # The first clipped request leaves at most three spare pairs (6 - 3).
        # Grant remainders to the next highest requests without oversubscription.
        for _ in range(3):
            spare=len(pool)//2-(fan-1).sum()
            next_request=(fan>1).sum()
            more=torch.minimum(demand,spare)
            extra=torch.where(more>=3,4,torch.where(more>=1,2,1))
            fan=torch.where(a==next_request,extra,fan)
        groups.append((high[fan>1],tier[fan>1],fan[fan>1],pool))
    src,tier,fan=(torch.cat(col) for col in list(zip(*groups))[:3])
    owner=torch.arange(len(src),device=task.device).repeat_interleave(fan-1)
    # Select precisely as many low pairs as new slots in each task.
    counts=torch.bincount(task[src[owner]].long(),minlength=5).tolist()
    low=torch.cat([group[3][:2*count] for group,count in zip(groups,counts,strict=True)]).view(-1,2)
    coin=torch.randint(2,(len(low),),generator=generator,device=task.device)
    ix=torch.arange(len(low),device=task.device)
    return Plan(src,tier,fan,owner,low[ix,coin],low[ix,1-coin])


def transfer(weight,last,p):
    """Divide the current source weight. Assign two units to each surviving low lane."""
    w=weight[p.src]/p.fan
    weight[p.src]=w
    weight[p.dst]=w[p.owner]
    weight[p.keep]=2.
    last[p.dst]=last[p.src][p.owner]


class TreeAudit:
    """Segments stop at a terminal, another split, or the fixed training cutoff."""
    def __init__(self,n,device,prefix):
        if not prefix:
            raise ValueError('A fresh NIST_SPLIT_AUDIT path is required for recursive splits')
        self.prefix=prefix
        self.ids=torch.zeros(n,dtype=torch.long,device=device)
        self.end=torch.zeros(1,dtype=torch.long,device=device)
        self.safety=torch.zeros_like(self.end)
        self.n=0
        self.rows=[]
        self.segment_slots=[]
        self.bucket=torch.zeros((len(WEIGHTS)*5,3),device=device,dtype=torch.long)
        self.levels=torch.tensor(WEIGHTS,device=device)
        self.pre_mass=None
        self.slots=None

    def open(self,tick,task,age,score,w,p):
        ns,nc=len(p.src),len(p.dst)
        assert 0<ns<=nc and nc==len(p.keep)
        s=p.src[p.owner]
        ids=torch.cat((p.src,p.dst,p.keep))
        torch._assert_async(((task[s]==task[p.dst]) & (task[s]==task[p.keep]) &
                            (score[s]>=score[p.dst]) & (score[s]>=score[p.keep])).all(),'bad pair')
        torch._assert_async(((w[p.keep]==1) & (w[p.dst]==1) & (self.ids[p.dst]==0) &
                             (self.ids[p.keep]==0)).all(),'recycled low lane')
        old=self.ids[p.src]
        torch._assert_async(((old>0)==(w[p.src]<1)).all(),'invalid parent')
        hi=self.n+ns+2*nc
        assert hi<2**24  # segment ids are stored exactly in float32
        if hi>=len(self.end):
            size=max(hi+1,2*len(self.end),4096)
            self.end=torch.cat((self.end,self.end.new_zeros(size-len(self.end))))
            self.safety=torch.cat((self.safety,self.safety.new_zeros(size-len(self.safety))))
        # A negative code is the tick at which this *segment* splits again.
        # The episode continues, and every descendant retains its parent's clock.
        self.end[old[old>0]]=-tick
        index=torch.arange(self.n+1,hi+1,device=w.device)
        first=index[:ns]
        group=torch.cat((first,first[p.owner],first[p.owner]))
        role=torch.cat((torch.zeros_like(first),torch.ones_like(s),torch.full_like(s,2)))
        child=w[p.src]/p.fan
        row=torch.stack((torch.full_like(ids,tick),task[ids],
                         torch.cat((age[p.src],age[s],age[p.keep])),
                         torch.cat((child,child[p.owner],torch.full_like(w[p.keep],2))),
                         torch.cat((old,old[p.owner],torch.zeros_like(s))),group,role,
                         torch.cat((p.tier,p.tier[p.owner],p.tier[p.owner])),
                         torch.cat((score[p.src],score[s],score[p.keep])),
                         torch.cat((torch.zeros_like(first),age[p.dst],torch.zeros_like(s))),
                         torch.cat((torch.zeros_like(child),score[p.dst],torch.zeros_like(w[p.keep])))),1)
        self.rows.append(row.float())
        self.ids[ids]=index
        self.n=hi
        self.pre_mass=w.double().sum()
        return ids

    def check_transfer(self,w,ids,slots):
        # Snapshot after copying so each segment has its own effective initial slot.
        self.segment_slots.append(slots[ids].int())
        torch._assert_async(self.pre_mass==w.double().sum(),'split changed weight sum')
        torch._assert_async((w[ids]==self.rows[-1][:,3]).all(),'split weight mismatch')
        self.pre_mass=None

    def add(self,tick,task,w,done,failed,safety):
        # Powers of two from 1/16 through 2 yield integer levels 0..5.
        level=torch.log2(w).long()+4
        torch._assert_async(((level>=0)&(level<len(WEIGHTS))).all(),'invalid level')
        torch._assert_async(((self.levels[level]==w) & ((w==1)==(self.ids==0))).all(),'invalid lineage')
        self.bucket.index_add_(0,task+5*level,torch.stack((torch.ones_like(done),done,failed),1).long())
        self.end.scatter_add_(0,self.ids,done.long()*(2*tick)+failed.long())
        self.safety.scatter_add_(0,self.ids,(safety & done).long())
        self.ids.masked_fill_(done,0)

    @torch.inference_mode()
    def flush(self,tick,multi,primary):
        if multi:
            dist.all_reduce(self.bucket)
        if primary:
            print('TREE_BUCKETS',tick,self.bucket.view(len(WEIGHTS),5,3).tolist(),flush=True)
        self.bucket.zero_()

    @torch.inference_mode()
    def save(self,tick,rank,*,folder=None):
        dest=Path(f'{self.prefix}-{rank}.pt')
        if folder is not None:
            dest=folder/dest.name
        rows=torch.cat(self.rows).cpu() if self.rows else torch.empty((0,len(FIELDS)))
        end=self.end[1:self.n+1].cpu()
        assert rows.shape==(self.n,len(FIELDS)) and len(end)==self.n
        assert int((end==0).sum())==int((self.ids>0).sum())
        safety=self.safety[1:self.n+1].cpu()
        assert ((safety==0)|((safety==1)&(end>0)&(end%2==1))).all()
        origin=torch.cat(self.segment_slots).cpu() if self.segment_slots else torch.empty(0,dtype=torch.int32)
        assert origin.shape==end.shape
        with dest.open('xb') as stream:
            torch.save(dict(ticks=tick,rank=rank,fields=list(FIELDS),rows=rows,end=end,safety=safety.bool(),
                            segment_slots=origin,
                            slot_totals=self.slots.data() if self.slots is not None else None),stream)
        print('TREE_EVENTS',rank,self.n,int((end<0).sum()),int((end==0).sum()),flush=True)
