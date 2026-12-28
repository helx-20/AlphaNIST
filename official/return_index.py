"""Only the most recent earlier complete-start safety failure may supply a row."""
import numpy as np
import torch

BACK=8
COIN=907000


class Index:
    def __init__(self,n,slots,device,seed):
        self.n=n
        self.src=torch.full((slots,),-1,dtype=torch.long,device=device)
        self.clock=torch.zeros_like(self.src)
        self.offset=torch.zeros(n,dtype=torch.long,device=device)
        self.toss=np.random.Generator(np.random.PCG64(COIN+seed))
        self.next=self.offset.bool()[:0]
        self.log=[]

    def pick(self,slot):
        n=len(slot)
        if len(self.next)<n:
            u=self.toss.integers(0,2**32,size=max(n,65536),dtype=np.uint32)
            self.next=torch.cat((self.next,torch.from_numpy(u<2**31).to(slot.device)))
        toss,self.next=self.next[:n],self.next[n:]
        offset=torch.where(toss,self.clock[slot],0)
        label=torch.where(offset>0,self.src[slot],-1)
        self.log.append(torch.stack((label,offset),1).int())
        return offset

    def put(self,tick,slot,age,unsafe):
        # Inverted lane rank makes amax resolve a simultaneous tie to the first lane.
        i=torch.where(unsafe&(self.offset==0))[0]
        code=tick*self.n+self.n-1-i
        self.src.scatter_reduce_(0,slot[i],code,reduce='amax',include_self=True)
        keep=i[self.src[slot[i]]==code]
        clock=(age[keep]+1-BACK).clamp_min(0)
        self.clock[slot[keep]]=clock
        return keep[clock>0]
