"""Change the start location only. Do not consume the sampler or policy RNG for decisions."""
import numpy as np
import torch
from return_index import Index as Original, COIN, BACK


class Index(Original):
    def __init__(self,n,slots,device,seed,less):
        super().__init__(n,slots,device,seed)
        assert type(less) is bool and BACK==8
        self.cut=torch.tensor([4,4,1 if less else 4,7,1],device=device,dtype=torch.long)*2**29
        self.closed=torch.zeros_like(self.src)
        self.lost=torch.zeros_like(self.src)
        self.active=torch.full_like(self.offset,-1)
        self.next=self.offset[:0]
        self.pending=None
        self.classes=[]

    def pick(self,slot):
        assert self.pending is None
        n=len(slot)
        if len(self.next)<n:
            u=self.toss.integers(0,2**32,size=max(n,65536),dtype=np.uint32)
            self.next=torch.cat((self.next,torch.from_numpy(u.astype(np.int64)).to(slot.device)))
        value,self.next=self.next[:n],self.next[n:]
        seen,lost=self.closed[slot],self.lost[slot]
        group=torch.where(seen<2,seen,2+(lost>0).long()+(lost==seen).long())
        height=self.clock[slot]
        offset=torch.where(value<self.cut[group],height,0)
        self.pending=torch.where(offset>0,self.src[slot],-1)
        self.classes.append(torch.where(height>0,group,-1).to(torch.int8))
        self.log.append(torch.stack((self.pending,offset),1).int())
        return offset

    def finish(self,slot,done,failed):
        # All draws at this tick were made against the previous counts.
        use=done&(self.active>=0)&(self.active==self.src[slot])
        self.closed.scatter_add_(0,slot,use.long())
        self.lost.scatter_add_(0,slot,(use&failed).long())

    def put(self,tick,slot,age,unsafe):
        # Clear counts also for short failures and duplicate writes. Same value on a tie.
        i=super().put(tick,slot,age,unsafe)
        self.closed.index_fill_(0,slot[unsafe&(self.offset==0)],0)
        self.lost.index_fill_(0,slot[unsafe&(self.offset==0)],0)
        return i

    def begin(self,ids):
        # The read can use a write replaced within this very tick. Keep the ID that was picked.
        assert self.pending is not None and self.pending.shape==ids.shape
        self.active[ids]=self.pending
        self.pending=None
