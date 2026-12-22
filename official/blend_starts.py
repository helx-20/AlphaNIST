"""Delayed reset adaptation with per-step safety branching.

Keep the proposal ratio separate from the lineage weight. Each retained start
casts one vote in the failure estimator even if its descendants split again.
"""
import torch
from online_starts import SPAN,CAP,HALF,PSEUDO
from target_reset import TestStarts,probabilities

# divisor of the number of fresh lanes, history-dependent mass within task
BLENDS={'blendlow':(4,.25),'blendhigh':(4,.50),'widelow':(2,.25),'widehigh':(2,.50)}


def bound(method):
    d,mix=BLENDS[method]
    return (d/(d-1))/(1.-mix)


def fp_bound(method):
    # Both factors are stored separately and multiplied in float32.
    d,mix=BLENDS[method]
    return float(torch.tensor(d/(d-1),dtype=torch.float32)*
                 torch.tensor(1./(1.-mix),dtype=torch.float32))


def votes(ends,n,first,k):
    """Use complete descendants of retained starts in [first, first+SPAN)."""
    pos,root,slot,path,done,failed,safety=ends.long().T
    starts=root//n
    select=(starts>=first)&(starts<first+SPAN)
    idx=slot[select]
    duration=pos[select]//n+1-starts[select]
    assert done[select].all() and ((duration>=1)&(duration<=CAP)).all()
    assert ((path[select]>=1)&(path[select]<=32)).all()
    assert ((failed[select]<=done[select])&(failed[select]>=safety[select])).all()
    w=path[select].double().reciprocal()
    roots,i=torch.unique(root[select],return_inverse=True)
    total=w.new_zeros(len(roots)).index_add_(0,i,w)
    assert len(total) and (total-1).abs().max()<1.e-10
    values=torch.stack((duration,torch.ones_like(duration),failed[select]),1)*w[:,None]
    result=torch.zeros(k,3,dtype=torch.float64,device=ends.device)
    result.index_add_(0,idx,values)
    # Integer counts avoid accumulation error for thirds and other non-dyadic fans.
    result[:,1].round_()
    return result


def law(cells,history,mix):
    cost,n,bad=history.T
    assert torch.isfinite(history).all() and (history>=0).all()
    assert ((bad<=n+1.e-7)&(n<=cost+1.e-7)&(cost<=CAP*n+1.e-6)).all()
    task=cells.long()%5
    sums=history.new_zeros((5,3)).index_add_(0,task,history)[task]
    total,visits,failed=sums.T
    prior=(failed+1)/(visits+100)
    length=(total+640)/(visits+10)
    score=((bad+PSEUDO*prior)/(cost+PSEUDO*length)).sqrt()
    return probabilities(cells,score,mix=mix)[1]


class BlendStarts(TestStarts):
    def __init__(self,cells,seed,method):
        super().__init__(cells,seed)
        self.method=method
        self.divisor,self.mix=BLENDS[method]
        self.max_weight=bound(method)
        self.cells=cells.cpu().clone()
        self.buffer=self.q[:0]
        self.uniforms=[]
        self.history=torch.zeros(len(cells),3,dtype=torch.float64)
        self.laws=[self.q.cpu().clone()]
        self.cdfs=[self.cdf.cpu().clone()]
        self.first=[0]
        self.offsets=[0]
        self.previous=self.ratio
        self.ticks=0
        self.sealed=False
        self.issues=[]

    def attach(self,acc,tickets=None,*,record_weight=False):
        assert tickets is None and not record_weight
        old=super().attach(acc,record_weight=False)
        reset=acc._sampler.reset
        n=len(acc.sampled_slots)
        def issue(*,env_ids):
            if not self.sealed and len(env_ids):
                tick=0 if self.total==0 else self.ticks+1
                self.issues.append(tick*n+env_ids.to(torch.int32))
            return reset(env_ids=env_ids)
        acc._sampler.reset=issue
        return old

    def draw(self,n):
        if not 0<=n<=65536:
            raise ValueError('unexpected draw size')
        if len(self.buffer)<n:
            u=torch.rand(65536,device=self.q.device,dtype=torch.float64,generator=self.generator)
            if not self.sealed:
                self.uniforms.append(u)
            self.buffer=torch.cat((self.buffer,u))
        # Only uniforms can outlive a proposal version.
        u,self.buffer=self.buffer[:n],self.buffer[n:]
        ids=self.order[torch.searchsorted(self.cdf,u,right=True)]
        self.total+=n
        self.counts.index_add_(0,ids,torch.ones_like(ids))
        return ids

    def origin(self,slot,age):
        start=self.ticks-age
        torch._assert_async(((age>=0)&(age<CAP)&(start>=0)).all(),'invalid issue time')
        return torch.where(start<self.first[-1],self.previous[slot],self.ratio[slot])

    @torch.inference_mode()
    def observe(self,tick,ends,n):
        # The reset triggered by action tick already drew its new slot. A change
        # made here first affects resets triggered by the following action.
        assert not self.sealed and tick==self.ticks+1 and len(ends)==tick
        self.ticks=tick
        first=tick+1
        if first!=len(self.laws)*SPAN+CAP:
            return
        start=(len(self.laws)-1)*SPAN
        data=torch.cat(ends[start:tick]).cpu()
        bucket=votes(data,n,start,len(self.cells))
        self.history.mul_(2.**(-SPAN/HALF)).add_(bucket)
        q=law(self.cells,self.history,self.mix)
        self.previous=self.ratio
        self.q=q.to(self.p.device)
        self.ratio=(self.p/self.q).float()
        self.cdf=self.q[self.order].cumsum(0)
        assert (self.cdf.diff()>0).all() and abs(self.cdf[-1].item()-1)<1.e-10
        self.cdf[-1]=1.
        self.laws.append(q)
        self.cdfs.append(self.cdf.cpu().clone())
        self.first.append(first)
        self.offsets.append(self.total)

    def audit(self):
        assert not self.sealed and self.ticks>0 and self.total==int(self.counts.sum())
        self.sealed=True
        return dict(seed=self.seed,total=self.total,proposal=self.method,mix=self.mix,half=HALF,
                    boundaries=list(self.first),limits=self.offsets+[self.total],
                    laws=torch.stack(self.laws),cdf=torch.stack(self.cdfs),
                    issues=torch.cat(self.issues).cpu(),uniforms=torch.cat(self.uniforms)[:self.total].cpu().clone())
