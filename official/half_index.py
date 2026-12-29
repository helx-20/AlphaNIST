"""Keep the read decision ahead of the current write and one independent draw per reset."""
import torch
import numpy as np
from return_index import Index as Original,COIN

BACK=24


def half(length,wide):
    return torch.where(length<=8,(length+1)//2,torch.where(length>32,24 if wide else 8,8))


def read(draw,origin,wide):
    return draw<torch.where(origin>=33,7 if wide else 4,4)


def frame(phase,final_age,wide):
    return (phase+BACK-half(final_age+1,wide))%BACK


class Index(Original):
    def __init__(self,n,slots,device,seed,wide):
        super().__init__(n,slots,device,seed)
        assert type(wide) is bool
        self.wide=wide
        self.origin=torch.zeros_like(self.clock)
        self.next=torch.empty(0,device=device,dtype=torch.int8)

    def pick(self,slot):
        n=len(slot)
        if len(self.next)<n:
            u=self.toss.integers(0,2**32,size=max(n,65536),dtype=np.uint32)
            self.next=torch.cat((self.next,torch.from_numpy((u>>29).astype(np.int8)).to(slot.device)))
        u,self.next=self.next[:n],self.next[n:]
        offset=torch.where(read(u,self.origin[slot],self.wide),self.clock[slot],0)
        label=torch.where(offset>0,self.src[slot],-1)
        self.log.append(torch.stack((label,offset),1).int())
        return offset

    def put(self,tick,slot,age,unsafe):
        i=torch.where(unsafe&(self.offset==0))[0]
        code=tick*self.n+self.n-1-i
        self.src.scatter_reduce_(0,slot[i],code,reduce='amax',include_self=True)
        keep=i[self.src[slot[i]]==code]
        n=age[keep]+1
        self.origin[slot[keep]]=n
        clock=(n-half(n,self.wide)).clamp_min(0)
        self.clock[slot[keep]]=clock
        return keep[clock>0]
