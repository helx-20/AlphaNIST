"""Delayed feedback for uniform-target resets. No branch or action selection."""
import torch
from target_reset import TestStarts,probabilities
from slot_prior import PRIORS,LONG_PRIORS,value
from reset_schedule import SCHEDULE,fraction
from bounded_reset import LIMITS,allocate
from nested_reset import TASK_MIX,propose as nested,floor
from risk_bands import BANDS,LONG_BANDS,score as stratified
from joint_reset import ACROSS as JOINT,TASK_STRENGTH,propose as across
from cause_tilt import TILTS,mass
from late_reset import LATE,retained
from reset_strata import STRATIFIED as STRATA,ResetStrata

SPAN=50*32
CAP=350
HALF=300*32
PSEUDO=32
MIX=.5
# Values are proposal mass and the half-life measured in policy updates.
MEMORY={'mild':(.25,300),'strong':(.75,300),'recent':(.5,100),'long':(.5,900)}
FIELDS=('end','lane','slot','length','result','ratio_bits','ticket')
# result 0: incomplete (including a reset at the boundary), 1: clean, 2: timeout, 3: unsafe.


def options(method):
    if method=='latetask':
        # Two half mixtures, so the joint density ratio is at least one quarter.
        return .75,HALF
    if method in LATE:
        _,mix,half=LATE[method]
        return mix,half*32
    if method in TASK_STRENGTH:
        return TASK_STRENGTH[method],HALF
    if method in TASK_MIX:
        return 1.-floor(method),HALF
    if method in SCHEDULE:
        return max(SCHEDULE[method]),HALF
    if method in LONG_PRIORS or method in LONG_BANDS:
        return MIX,900*32
    if method in STRATA:
        return (0. if method=='strata' else MIX),HALF
    if method in ('history','rms',*PRIORS,*BANDS,*JOINT,*TILTS):
        return MIX,HALF
    mix,updates=MEMORY[method]
    return mix,updates*32


def propose(cells,h,method='history',band_info=None,*,refresh=None):
    """Posterior failure probability per expected action, estimated within task."""
    if method=='latetask':
        # The within-task signal is late safety. Task shares use all failures,
        # exactly as in bytask on the same history.
        assert band_info is None and h.shape==(len(cells),4)
        assert (h[:,2]<=h[:,3]+1e-8).all()
        conditional=propose(cells,h[:,:3],'latehazard')
        task_only=across(cells,h[:,[0,1,3]],'bytask')
        p=probabilities(cells)[0]
        q=conditional*(task_only/p)
        task=cells.long()%5
        assert (q>=p*.25).all()
        torch.testing.assert_close(torch.bincount(task,q),torch.bincount(task,task_only),rtol=0.,atol=1e-12)
        return q
    assert h.dtype==torch.float64 and h.shape==(len(cells),3) and (h>=0).all()
    assert (band_info is not None)==(method in BANDS)
    if method=='strata':
        return probabilities(cells)[0]
    if method in JOINT:
        return across(cells,h,method)
    if method in BANDS:
        intensity=stratified(cells,h,method,band_info)
        if method in TASK_MIX:
            return nested(cells,h,method,intensity)
        if method in LIMITS:
            return allocate(cells,intensity,method)
        if method in SCHEDULE:
            assert refresh is not None and refresh>=1
            part=fraction(method,refresh)
            return probabilities(cells,intensity,mix=part,strong=part==.75)[1]
        return probabilities(cells,intensity,mix=MIX)[1]
    if method in (*PRIORS,*LONG_PRIORS):
        return probabilities(cells,value(cells,h,method),mix=MIX)[1]
    cost,n,bad=h.T
    assert (bad<=n).all() and (n<=cost).all() and (cost<=CAP*n+1e-6).all()
    task=cells.long()%5
    sums=h.new_zeros((5,3)).index_add_(0,task,h)[task]
    total,visits,failed=sums.T
    prior=(failed+1)/(visits+100)
    avg=(total+640)/(visits+10)
    # Both smoothed means have denominator n + PSEUDO, which cancels.
    score=((bad+PSEUDO*prior)/(cost+PSEUDO*avg)).sqrt()
    mix,_=options(method)
    return probabilities(cells,score,mix=mix,strong=mix==.75)[1]


class OnlineStarts(TestStarts):
    """Draw with the latest law. A live lane keeps its original weight."""
    block=128

    def __init__(self,cells,seed,method='history',band_info=None):
        super().__init__(cells,seed)
        self.method=method
        assert (method in BANDS)==(band_info is not None)
        self.band_info=band_info
        self.mix,self.half=options(method)
        self.max_weight=1./(1-self.mix)
        self.guided=True
        self.buffer=self.q[:0]
        self.uniforms=[]
        self.cells=cells.cpu().clone()
        width=4 if method=='latetask' else 3
        self.history=torch.zeros((len(cells),width),dtype=torch.float64)
        self.strata=ResetStrata(self.cells,self.p,method,seed) if method in STRATA else None
        self.tables=[self.q.cpu().clone()]
        self.cdfs=[self.cdf.cpu().clone()]
        self.boundaries=[0]
        self.issued=[0]
        self.pending={}
        self.chunks=[]
        self.ticks=0
        self.offset=0
        self.previous=self.ratio.clone()
        self.sealed=False

    def attach(self,acc,tickets=None,*,record_weight=True):
        assert record_weight and tickets is None
        self.acc=acc
        self.n=len(acc.sampled_slots)
        self.buf=torch.empty((self.block,self.n,5),dtype=torch.int32,device=self.p.device)
        self.tickets=torch.full_like(acc.sampled_slots,-1,dtype=torch.long)
        return super().attach(acc,self.tickets)

    def draw(self,n):
        if not 0<=n<=65536:
            raise ValueError('unexpected reset size')
        if len(self.buffer)<n:
            u=torch.rand(65536,device=self.q.device,dtype=torch.float64,generator=self.generator)
            if not self.sealed:
                self.uniforms.append(u)
            self.buffer=torch.cat((self.buffer,u))
        # Do not cache slot IDs across proposal updates.
        u,self.buffer=self.buffer[:n],self.buffer[n:]
        if self.strata is not None and self.total and n:
            ids=self.strata.locate(u,self.cdf,not self.sealed)
        else:
            ids=self.order[torch.searchsorted(self.cdf,u,right=True)]
        start=0 if self.total==0 else self.ticks+1
        self.total+=n
        self.counts.index_add_(0,ids,torch.ones_like(ids))
        if not self.sealed:
            cohort=start//SPAN
            if cohort not in self.pending:
                self.pending[cohort]=[torch.zeros_like(self.counts),torch.zeros_like(self.history)]
            self.pending[cohort][0].index_add_(0,ids,torch.ones_like(ids))
        return ids

    def _flush(self):
        k=self.ticks-self.offset
        if k==0:
            return
        data=self.buf[:k]
        i,j=torch.where(data[:,:,2]>0)
        row=torch.cat((torch.stack((self.offset+i+1,j),1).int(),data[i,j]),1).cpu()
        self.chunks.append(row)
        self.offset=self.ticks
        if len(row):
            t,_,slot,length,result,_,_=row.long().T
            cohort=(t-length)//SPAN
            if self.method in ('latetask','lateband'):
                bad=(result==3)&(length>5)
            elif self.method in LATE:
                bad=retained(length,result,self.method)
            else:
                bad=mass(length,result,self.method) if self.method in TILTS else result>1
            fields=(length,torch.ones_like(t),bad)
            if self.method=='latetask':
                fields=(*fields,result>1)
            count=torch.stack(fields,1).double()
            for c in cohort.unique().tolist():
                mask=cohort==c
                self.pending[c][1].index_add_(0,slot[mask],count[mask])

    def _refresh(self):
        self._flush()
        first=self.ticks+1
        c=(first-CAP)//SPAN-1
        assert first==(c+1)*SPAN+CAP and c+1==len(self.tables)
        issued,closed=self.pending.pop(c)
        # The last start in this cohort has now had all 350 actions.
        assert torch.equal(issued.cpu(),closed[:,1]) and int(issued.sum())>0
        self.history.mul_(2.**(-SPAN/self.half)).add_(closed)
        law=propose(self.cells,self.history,self.method,self.band_info,refresh=c+1)
        self._set_law(first,law)

    def _set_law(self,first,q):
        self.previous=self.ratio
        self.q=q.to(self.p.device)
        self.ratio=(self.p/self.q).float()
        if self.strata is not None:
            self.order=self.strata.refresh(q)
        self.cdf=self.q[self.order].cumsum(0)
        assert (self.cdf.diff()>0).all() and abs(self.cdf[-1].item()-1)<1.e-10
        self.cdf[-1]=1.
        self.boundaries.append(first)
        self.tables.append(q)
        self.cdfs.append(self.cdf.cpu().clone())
        self.issued.append(self.total)

    def observe(self,tick,slots,age,w,done,failed,unsafe,tickets):
        # Called after auto-reset. All arguments refer to the action just taken.
        assert tick==self.ticks+1 and not self.sealed
        start=self.ticks-age
        expected=torch.where(start<self.boundaries[-1],self.previous[slots],self.ratio[slots])
        torch._assert_async(((start>=0)&(age>=0)&(age<CAP)&(expected==w)&
                             (~unsafe|failed)&(~failed|done)&((age+1<CAP)|done)).all(),
                            'Invalid online outcome, age or weight')
        row=self.buf[self.ticks-self.offset]
        row[:,0].copy_(slots)
        row[:,1].copy_(age+1)
        row[:,2].copy_(done.int()+failed.int()+unsafe.int())
        row[:,3].copy_(w.contiguous().view(torch.int32))
        row[:,4].copy_(tickets)
        self.ticks=tick
        if tick+1>SPAN and (tick+1-CAP)%SPAN==0:
            self._refresh()
        elif tick-self.offset==self.block:
            self._flush()

    def audit(self):
        assert not self.sealed and self.ticks>0 and self.total==int(self.counts.sum())
        self.sealed=True
        self._flush()
        rows=torch.cat(self.chunks)
        assert len(rows)+self.n==self.total
        tail=torch.zeros((self.n,len(FIELDS)),dtype=torch.int32)
        tail[:,0]=self.ticks
        tail[:,1]=torch.arange(self.n)
        tail[:,2]=self.acc.sampled_slots.cpu().int()
        tail[:,4]=0
        tail[:,5]=self.acc.episode_ratio.cpu().contiguous().view(torch.int32)
        tail[:,6]=self.tickets.cpu().int()
        last=torch.zeros(self.n,dtype=torch.int32)
        last.scatter_reduce_(0,rows[:,1].long(),rows[:,0],reduce='amax')
        tail[:,3]=self.ticks-last
        assert ((tail[:,3]>=0)&(tail[:,3]<CAP)).all()
        out=dict(seed=self.seed,total=self.total,fields=list(FIELDS),boundaries=self.boundaries,
                 limits=self.issued+[self.total],laws=torch.stack(self.tables),cdf=torch.stack(self.cdfs),
                 uniforms=torch.cat(self.uniforms)[:self.total].cpu().clone(),
                 rows=torch.cat((rows,tail)))
        if self.method in BANDS:
            out['band_info']=self.band_info
        if self.strata is not None:
            out.update(self.strata.data())
        if self.method in (*MEMORY,*PRIORS,*BANDS,*JOINT,*TILTS,*LATE,*STRATA,*LONG_PRIORS,'latetask'):
            out.update(proposal=self.method,mix=self.mix,half=self.half)
        return out
