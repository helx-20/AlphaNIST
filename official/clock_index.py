"""A fresh archive starts four actions before failure. Only its designated retry votes."""
import numpy as np
import torch

BACK=8
COIN=907000


class Index:
    def __init__(self,n,slots,device,seed,adapt):
        self.n=n
        self.adapt=adapt
        self.src=torch.full((slots,),-1,dtype=torch.long,device=device)
        self.clock=torch.zeros_like(self.src)  # age at which the original attempt failed
        self.lead=torch.full_like(self.src,4)
        self.owner=torch.full_like(self.src,n)
        self.pointer=torch.full_like(self.src,-1)
        self.next_free=0
        self.offset=torch.zeros(n,dtype=torch.long,device=device)
        self.chosen=torch.zeros_like(self.offset)
        self.live=torch.full_like(self.offset,-1)
        self.decides=torch.zeros_like(self.offset,dtype=torch.bool)
        self.toss=np.random.Generator(np.random.PCG64(COIN+seed))
        self.next=self.offset.bool()[:0]
        self.log=[]
        self.pending=None
        self.moves=torch.zeros((3,2,2),dtype=torch.int64,device=device)

    def pick(self,slot,ids):
        assert self.pending is None
        n=len(slot)
        if len(self.next)<n:
            u=self.toss.integers(0,2**32,size=max(n,65536),dtype=np.uint32)
            self.next=torch.cat((self.next,torch.from_numpy(u<2**31).to(slot.device)))
        toss,self.next=self.next[:n],self.next[n:]
        lead=torch.where(toss&(self.clock[slot]>BACK),self.lead[slot],0)
        offset=torch.where(lead>0,self.clock[slot]-lead,0)
        label=torch.where(lead>0,self.src[slot],-1)
        # Keep the existing leader until AFTER this draw, even if it just terminated.
        open_vote=(lead>0)&(self.owner[slot]==self.n)
        choices=torch.where(open_vote,ids,self.n)
        self.owner.scatter_reduce_(0,slot,choices,reduce='amin',include_self=True)
        leader=open_vote&(self.owner[slot]==ids)
        self.pending=(ids,label,leader)
        self.log.append(torch.stack((label,offset,lead,leader.long()),1).int())
        return offset,lead

    def close(self,slot,done,bad):
        if self.pending is None:
            torch._assert_async((~done).all(),'missing reset')
            return
        ids,label,leader=self.pending
        torch._assert_async((done[ids].all()&(done.long().sum()==len(ids))&(~bad|done).all()),
                            "wrong closing set")
        self.pending=None
        # These are outgoing roles. An incoming leader can be on the same lane.
        lane=ids[self.decides[ids]]
        keys=slot[lane]
        ok=self.live[lane]==self.src[keys]
        v=lane[ok]
        s=keys[ok]
        failed=bad[v]
        prev=self.lead[s]
        torch._assert_async(((self.owner[s]==v)&(self.offset[v]==self.clock[s]-prev)).all(),
                            'leader clock mismatch')
        if self.adapt:
            self.lead[s]=torch.where(failed,(prev*2).clamp_max(8),(prev//2).clamp_min(2))
        self.owner[s]=self.n
        torch._assert_async(((self.chosen[v]==prev)&(self.live[v]>=0)).all(),'bad lead')
        # Old records need the original lead, even after the archive was replaced.
        ix=(self.chosen[lane]//4).long()
        self.moves.view(-1).scatter_add_(0,ix*4+bad[lane].long()*2+ok.long(),torch.ones_like(lane))
        self.live[ids]=label
        self.decides[ids]=leader
        self.chosen[ids]=self.log[-1][:,2].long()

    def put(self,tick,slot,age,unsafe):
        # Latest tick, then smallest environment index. Short failures invalidate the slot.
        i=torch.where(unsafe&(self.offset==0))[0]
        code=tick*self.n+self.n-1-i
        self.src.scatter_reduce_(0,slot[i],code,reduce='amax',include_self=True)
        keep=i[self.src[slot[i]]==code]
        keys=slot[keep]
        clock=age[keep]+1
        self.clock[keys]=clock
        self.lead[keys]=4
        self.owner[keys]=self.n
        valid=keep[clock>BACK]
        keys=slot[valid]
        new=keys[self.pointer[keys]<0]
        self.pointer[new]=torch.arange(self.next_free,self.next_free+len(new),device=slot.device)
        self.next_free+=len(new)
        return valid
