"""Separate timing gains from access to additional freshly reset lanes."""
import torch
from stream_order import FULL,REF,ROOM,FIRST,STOP,Event,Stream

NAMES=('eight','shared','four','two')
PILOT=18910
FORMAL=(('First',18100),('Second',18196),('Third',18292))
LAST=FIRST+32
CHECK=tuple(range(2,LAST,2))
CLOCK=tuple(range(FIRST,LAST,2))
assert FIRST%32==0 and LAST<=STOP and len(CLOCK)==16


def split_budget(n,index,rank,t):
    assert t%8==0 and 0<=n<=32 and rank in (0,1)
    now=(n+((t//8+index+rank)&1))//2
    return now,n-now


def new_count(extra):
    # Reference births remain on the original 64-tick window. Only count candidates in the first half.
    when,lane=extra['resets'][:,0].long().div(FULL,rounding_mode='floor'),extra['resets'][:,0].long()%FULL
    candidate=torch.zeros(FULL,dtype=torch.bool)
    candidate[extra['order'][REF+ROOM:]]=True
    return int((candidate[lane]&(when>=FIRST)&(when<LAST)).sum())


class PaceOrder(Stream):
    def __init__(self,order,index,rank,early,*,source):
        assert source=='new8' and early==8 and rank in (0,1)
        super().__init__(order,index,rank,0)
        self.early=early
        self.methods=NAMES
        self.next_half=0
        self.focus=[0]*4
        self.plan=[0]*4

    def choose(self,t,age,z):
        assert self.i<len(CHECK) and t==CHECK[self.i]
        assert age.shape==(FULL,) and z.shape==(FULL,2) and z.dtype==torch.double
        pool=self.pool
        a=age[pool].long()
        assert (a>=0).all() and (a<=min(349,t)).all() and torch.isfinite(z[pool]).all()
        born=t-a
        assert (self.last[pool]<=born[:,None]).all()
        fresh=int((a==0).sum())
        net=z[pool,1]
        ok=((a>=8)&(a<=128)&(net>0))[:,None]&(self.last[pool]!=born[:,None])
        rank=net.argsort(descending=True,stable=True)
        use=torch.zeros_like(ok)
        plan=[32 if t%8==0 else 0,0,16 if t%4==0 else 0,8]
        for j in range(4):
            if j==1 and t%4==0:
                if t%8==0:
                    plan[1],self.next_half=split_budget(int(use[:,0].sum()),self.index,self.rank,t)
                else:
                    plan[1]=self.next_half
                    self.next_half=0
            n=min(fresh//2,plan[j])
            if n:
                use[rank[ok[rank,j]][:n],j]=True
        self.last[pool]=torch.where(use,born[:,None],self.last[pool])
        assert not (use&~ok).any()
        assert not ((self.last[pool,1]==born)&(self.last[pool,2]!=born)).any()
        limits=[min(n,fresh//2) for n in plan]
        take=use.sum(0).tolist()
        assert all(k<=n for k,n in zip(take,limits,strict=True))
        self.diag=dict(plan=plan,limits=limits)
        if t>=FIRST:
            for j in range(4):
                self.focus[j]+=take[j]
                self.plan[j]+=plan[j]
            if t%8==4:
                assert self.focus[1]<=self.plan[1]==self.focus[0]
        mask=use.any(1)
        s=pool[mask]
        n=len(s) if t>=FIRST else 0
        assert len(s)<=sum(take) and self.cursor+n<=ROOM
        d=self.order[REF+self.cursor:REF+self.cursor+n]
        self.i+=1
        self.cursor+=n
        return Event(t,s,d,use[mask],a[mask],fresh,min(32,fresh//2),take)

    def finish(self):
        assert self.i==len(CHECK) and self.cursor<=ROOM and self.next_half==0
        assert self.plan==[128,self.focus[0],128,128]
        assert self.focus[1]<=self.focus[0] and all(k<=128 for k in self.focus)
        return self.cursor
