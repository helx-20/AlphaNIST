"""Limited four-way safety branching with randomized 3-of-4 retention."""
from pathlib import Path
from typing import NamedTuple
import torch
import torch.distributed as dist
from survival_returns import CORRECTED
from protected_pool import PROTECTED

TWELFTHS=(3,6,12,16)
FIELDS=('tick','task','age','slot','fan','units_before','score','copy_count')
BUCKET=('steps','completed','failed','safety')
PERIOD=8
TUNED={'pulse':(4,100),'sparse':(16,100),'narrow':(8,200),'broad':(8,50),
       'softtime':(8,50),'producttime':(8,50),**CORRECTED,
       **{m:(8,50) for m in PROTECTED}}


def schedule(method):
    if method in TUNED:
        return TUNED[method]
    if method not in ('mean','split','repeat',None):
        raise ValueError(method)
    return PERIOD,100


def banner(period,quota):
    return (f'eligible age>0 w=1,0.5 top floor(n/{4*quota}) 4 floor(n/{quota}) 2 '
            f'floor 0.25 period {period} keep 3/4 coin')


class Plan(NamedTuple):
    src:torch.Tensor
    fan:torch.Tensor
    owner:torch.Tensor
    dst:torch.Tensor
    keep:torch.Tensor  # one row of three survivors per new copy
    sizes:tuple
    drop:torch.Tensor


def plan(task,age,weight,score,generator,*,origin=None,quota=100,low_score=None):
    """Rank by task. The first quarter of the selected fraction can branch four ways."""
    assert quota in (50,100,200)
    assert origin is None
    torch._assert_async((torch.isfinite(score)&(score>=0)&(score<=1)).all(),'bad safety score')
    if low_score is not None:
        assert low_score.shape==score.shape and quota==50 and low_score.dtype==torch.float64
        torch._assert_async(((low_score>=score)&(low_score<=1.000001)).all(),'bad pool score')
    eligible=(age>0)&((weight==1)|(weight==.5))
    sizes=[]
    sources=[]
    fans=[]
    pools=[]
    for t in range(5):
        ids=torch.where(eligible&(task==t))[0]
        n=len(ids)
        sizes.append(n)
        ranked=ids[score[ids].argsort(descending=True,stable=True)]
        low=ranked[n//quota:].flip(0)
        low=low[weight[low]==1]
        if low_score is not None:
            low=low[low_score[low].argsort(stable=True)]
        pools.append(low)
        # Every extra child needs a fresh quartet. First allocate two-way
        # events, then grant extra pairs of copies in descending risk order.
        capacity=len(low)//4
        src=ranked[:min(n//quota,capacity)]
        four=(torch.arange(len(src),device=task.device)<n//(4*quota))&(weight[src]==1)
        accepted=four&(four.long().cumsum(0)<=(capacity-len(src))//2)
        sources.append(src)
        fans.append(torch.where(accepted,4,2))
    src,fan=torch.cat(sources),torch.cat(fans)
    seq=torch.arange(len(src),device=task.device)
    owner=seq.repeat_interleave(fan-1)
    counts=torch.bincount(task[src[owner]].long(),minlength=5).tolist()
    groups=torch.cat([pool[:4*n] for pool,n in zip(pools,counts,strict=True)]).view(-1,4)
    drop=torch.randint(4,(len(owner),1),generator=generator,device=task.device)
    rolled=groups.gather(1,(drop+torch.arange(4,device=task.device))%4)
    return Plan(src,fan,owner,rolled[:,0],rolled[:,1:],tuple(sizes),drop.flatten())


def transfer(weight,last,p):
    child=weight[p.src]/p.fan
    weight[p.src]=child
    weight[p.dst]=child[p.owner]
    weight[p.keep]=4/3
    last[p.dst]=last[p.src][p.owner]


class LightAudit:
    """Check mass exactly in twelfths. Store one row per fork and totals per weight."""
    def __init__(self,n,device,prefix,method=None):
        self.period,self.quota=schedule(method)
        self.temporal=None
        self.retained=None
        self.protection=None
        self.per_check=[]
        if not prefix:
            raise ValueError('Expected a fresh split audit prefix')
        self.prefix=prefix
        self.slots=None
        self.levels=torch.tensor(TWELFTHS,device=device,dtype=torch.float32)/12
        self.bucket=torch.zeros((20,4),dtype=torch.long,device=device)
        self.total=torch.zeros_like(self.bucket)
        self.counts=torch.zeros((5,6),dtype=torch.long,device=device)
        self.rows=[]
        self.dropped=torch.zeros(4,device=device,dtype=torch.long)
        self.n=n

    def inspect(self,p):
        self.counts[:,0]+=torch.tensor(p.sizes,device=self.counts.device)
        self.per_check.append(p.sizes)

    def open(self,tick,task,age,score,w,p,slots):
        assert tick>0 and tick%self.period==0 and p.keep.shape==(len(p.dst),3)
        group=torch.cat((p.dst[:,None],p.keep),1)
        s=p.src[p.owner]
        ids=torch.cat((p.src,p.dst,p.keep.flatten()))
        selected=torch.bincount(ids,minlength=self.n)
        torch._assert_async((selected<=1).all(),'overlapping fork and survivor assignments')
        torch._assert_async(((task[s,None]==task[group])&(score[s,None]>=score[group])&
                             (w[group]==1)).all(),'invalid low lanes')
        torch._assert_async((age[ids]>0).all(),'attempted to split a reset')
        before=w[p.src]
        torch._assert_async((((before==.5)|(before==1))&((p.fan==2)|(p.fan==4))&
                             (before/p.fan>=.25)).all(),'leaf limit exceeded')
        if self.temporal is not None:
            self.temporal.record(p)
        if self.protection is not None:
            self.protection.record(p)
        self.before=(w[ids]*12).round().long().sum()
        child=before/p.fan
        self.after=torch.cat((child,child[p.owner],torch.full_like(w[p.keep].flatten(),4/3)))
        self.expected=slots[s].clone()
        self.dest=p.dst
        t=task[p.src].long()
        nr=torch.ones_like(t)
        self.dropped.index_add_(0,p.drop,torch.ones_like(p.drop))
        self.counts[:,1:].index_add_(0,t,torch.stack((nr,p.fan==4,before<1,p.fan-1,
                                                      (p.fan-1)*int(tick%32!=0)),1).long())
        self.rows.append(torch.stack((torch.full_like(t,tick),t,age[p.src],slots[p.src],
                                      p.fan,before*12,score[p.src],p.fan-1),1).float())
        return ids

    def check_transfer(self,w,ids,slots):
        torch._assert_async((slots[self.dest]==self.expected).all(),'wrong source catalog slot')
        torch._assert_async((w[ids]==self.after).all(),'weight mismatch')
        torch._assert_async((w[ids]*12).round().long().sum()==self.before,'mass changed')

    def add(self,tick,task,w,done,failed,safety):
        level=(w>=.5).long()+(w>=1).long()+(w>1).long()
        torch._assert_async((self.levels[level]==w).all(),'unexpected split weight')
        stats=torch.stack((torch.ones_like(done),done,failed,safety&done),1).long()
        self.bucket.index_add_(0,task+5*level,stats)
        self.total.index_add_(0,task+5*level,stats)

    @torch.inference_mode()
    def flush(self,tick,multi,primary):
        if multi:
            dist.all_reduce(self.bucket)
        if primary:
            print('LIGHT_BUCKETS',tick,self.bucket.view(4,5,4).tolist(),flush=True)
        self.bucket.zero_()

    @torch.inference_mode()
    def save(self,tick,rank,*,folder=None):
        path=Path(f'{self.prefix}-{rank}.pt')
        if folder is not None:
            path=folder/path.name
        rows=torch.cat(self.rows).cpu() if self.rows else torch.empty(0,len(FIELDS))
        counts=self.counts.cpu()
        assert int(counts[:,1].sum())==len(rows)
        assert int(self.dropped.sum())==int(counts[:,4].sum())
        assert int(self.total[:,0].sum())==tick*self.n
        extra={} if self.temporal is None else {'temporal':self.temporal.data()}
        if self.protection is not None:
            extra['protection']=self.protection.data()
        if self.retained is not None:
            extra['retained']=self.retained.data()
        with path.open('xb') as out:
            torch.save(dict(ticks=tick,rank=rank,fields=list(FIELDS),rows=rows,
                            period=self.period,quota=self.quota,per_check=torch.tensor(self.per_check),
                            counts=counts,dropped=self.dropped.cpu(),twelfths=list(TWELFTHS),bucket_fields=list(BUCKET),
                            bucket=self.total.view(4,5,4).cpu(),slot_totals=self.slots.data(),**extra),out)
        print('LIGHT_END',rank,tick,counts.sum(0).tolist(),flush=True)
