"""One global binary fork into an unused reset, with explicit birth weights and untouched rewards."""
import torch
from light_split import Plan,LightAudit
from fresh_split import check_fresh,check_reward,rank_failure


def values(rule,probabilities,temporal,weights,length=None):
    assert weights.ndim==1 and probabilities.shape==(len(weights),3)
    torch._assert_async(((weights>0)&(weights<2.097)).all(),'invalid birth weight')
    if rule=='mixture':
        assert temporal.shape==weights.shape
        y=temporal.double()
    else:
        y=rank_failure(probabilities,weights)
        if rule=='duration':
            assert length.shape==weights.shape
            torch._assert_async(((length>=1.-1.e-10)&(length<=350.+1.e-10)).all(),'invalid cost')
            y=y/length.double().clamp_min(8)
        else:
            assert rule=='weighted'
    torch._assert_async((torch.isfinite(y)&(y>=0)&(y<1.10)).all(),'invalid global score')
    return y


def allocate(task,age,lineage,score,rng,limit=20,*,restricted=False):
    """Ties retain the original lane order. Destination randomness has its own generator."""
    assert 1<=limit<=128 and task.shape==age.shape==lineage.shape==score.shape and age.ndim==1
    ages=((age>=32)&(age<=128)) if restricted else age>0
    active=torch.where(ages&(lineage==1))[0]
    renewed=torch.where(age==0)[0]
    torch._assert_async(((age>=0)&(age<350)&((lineage==1)|(lineage==.5))).all(),'bad lanes')
    torch._assert_async((lineage[renewed]==1).all(),'reset lineage')
    eligible=torch.bincount(task[active].long(),minlength=5)
    ranked=active[score[active].argsort(descending=True,stable=True)]
    wish=min(limit,len(active))
    n=min(wish,len(renewed)//2)
    src=ranked[:n]
    dev=age.device
    idx=torch.arange(n,device=dev)
    choice=torch.randperm(len(renewed),device=dev,generator=rng)[:n]
    dst=renewed[choice]
    p=Plan(src,torch.full_like(src,2),idx,dst,idx.new_empty((n,0)),tuple(eligible.tolist()),choice)
    return p,(len(active),len(renewed),wish,n)


class ReplacementLog:
    """Retain draws and effective starts as distinct quantities, including the last unacted batch."""
    def __init__(self):
        self.scores=[]
        self.moves=[]
        self.totals=[]
        self.count=0
        self.skipped=0
        self.latest=None
        self.selected=[]
        self.inputs={}

    def count_starts(self,tick,age):
        assert tick==self.count and age.shape==(4096,)
        if not tick:
            self.latest=torch.zeros((),device=age.device,dtype=torch.long)
        self.latest.add_((age==0).long().sum())
        self.count+=1

    def panel(self,tick,p,birth,x,age,prob,forecast,value):
        s=p.src
        torch._assert_async(((age[s]>=32)&(age[s]<=128)).all(),'out of range')
        self.selected.append(torch.stack([prob[s],forecast[s,0],forecast[s,1],value[s]],1))
        if tick in (8,32,504,512,520,64000,64008,64360) or tick%3200==0:
            assert tick not in self.inputs
            self.inputs[tick]={k:z.detach().clone() for k,z in dict(
                x=x,age=age,value=value,p=prob,pred=forecast,weight=birth).items()}

    def record(self,tick,scores,p,budget,age,slots,roots,origin,prob):
        assert tick==8*(len(self.scores)+1)==self.count and not scores.requires_grad
        s,d=p.src,p.dst
        assert scores.shape==age.shape==slots.shape==roots.shape==origin.shape==(4096,)
        assert len(s)==len(d)==budget[-1] and p.keep.numel()==0
        torch._assert_async(((age[d]==0)&(roots[d]==tick*4096+d)).all(),'destination is not a new reset')
        torch._assert_async(((age[s]>0)&(roots[s]//4096+age[s]==tick)).all(),'source age mismatch')
        self.scores.append(scores.detach().clone())
        self.totals.append(budget)
        self.skipped+=len(d)
        rows=torch.stack((torch.full_like(d,tick),s,d,p.drop,roots[s],slots[s],
                          slots[d],age[s],origin[s].contiguous().view(torch.int32),
                          prob[s,1].contiguous().view(torch.int32),prob[s,2].contiguous().view(torch.int32)),1)
        self.moves.append(rows.int())

    def data(self,ticks):
        assert len(self.scores)==(ticks-1)//8 and ticks==self.count
        summaries={}
        if self.selected:
            assert len(self.selected)==len(self.moves)
            chosen=torch.cat(self.selected).cpu()
            assert chosen.shape==(self.skipped,4)
            summaries=dict(selected=chosen,panels={t:{k:v.cpu() for k,v in x.items()}
                                                   for t,x in self.inputs.items()})
        return dict(scores=torch.stack(self.scores).cpu(),moves=torch.cat(self.moves).cpu(),**summaries,
                    fields=['tick','source','dest','draw','root','slot','skipped_slot','age',
                            'origin_bits','safety_bits','timeout_bits'],
                    budget=torch.tensor(self.totals),skipped=self.skipped,acted=int(self.latest))


class RenewalAudit(LightAudit):
    """No survival lottery. Each split preserves the source's mass and consumes one unused reset."""
    def __init__(self,n,device,prefix,*,method):
        super().__init__(n,device,prefix,method='softtime')
        self.rule=method
        self.ended=torch.zeros(n,dtype=torch.bool,device=device)

    def add(self,tick,task,w,done,failed,safety):
        self.ended.copy_(done)
        super().add(tick,task,w,done,failed,safety)

    def open(self,tick,task,age,score,w,p,slots,storage):
        assert tick>0 and tick%self.period==0 and p.keep.shape==(len(p.dst),0)
        assert len(p.src)==len(p.dst) and len(p.src)>0
        ids=torch.cat((p.src,p.dst))
        torch._assert_async((torch.bincount(ids,minlength=self.n)<=1).all(),'overlapping assignments')
        torch._assert_async(((age[p.src]>0)&(age[p.dst]==0)&self.ended[p.dst]).all(),'nonterminal transfer')
        torch._assert_async(((p.fan==2)&(p.src[p.owner]==p.src)).all(),'fan mismatch')
        torch._assert_async((w[ids]==1).all(),'not a first split')
        self.before=check_fresh(storage,p.dst,tick%32)
        self.expected=slots[p.src].clone()
        self.dest=p.dst
        self.local=tick%32
        t=task[p.src].long()
        nr=torch.ones_like(t)
        self.counts[:,1:].index_add_(0,t,torch.stack((nr,0*nr,0*nr,nr,nr*int(self.local!=0)),1))
        self.rows.append(torch.stack((torch.full_like(t,tick),t,age[p.src],slots[p.src],
                                      p.fan,12*nr,score[p.src],nr),1).float())
        return ids

    def check_transfer(self,w,ids,slots,storage):
        torch._assert_async((slots[self.dest]==self.expected).all(),'wrong source catalog slot')
        torch._assert_async((w[ids]==.5).all(),'wrong binary mass')
        check_reward(storage,self.dest,self.local,self.before)

    @torch.inference_mode()
    def save(self,tick,rank,*,folder=None):
        from pathlib import Path
        from light_split import FIELDS,TWELFTHS,BUCKET
        from renew_plan import RULE,LIMIT
        assert RULE==self.rule and folder is None and self.temporal is None
        path=Path(f'{self.prefix}-{rank}.pt')
        rows=torch.cat(self.rows).cpu() if self.rows else torch.empty(0,len(FIELDS))
        counts=self.counts.cpu()
        assert int(counts[:,1].sum())==len(rows)==int(counts[:,4].sum())
        assert int(self.total[:,0].sum())==tick*self.n and self.period==8
        assert not self.total.view(4,5,4)[[0,3]].any()
        assert not counts[:,2:4].any() and not self.dropped.any()
        with path.open('xb') as out:
            torch.save(dict(ticks=tick,rank=rank,fields=list(FIELDS),rows=rows,
                            period=self.period,limit=LIMIT,rule=RULE,per_check=torch.tensor(self.per_check),
                            counts=counts,twelfths=list(TWELFTHS),bucket_fields=list(BUCKET),
                            bucket=self.total.view(4,5,4).cpu(),slot_totals=self.slots.data()),out)
        print('LIGHT_END',rank,tick,counts.sum(0).tolist(),flush=True)
