"""Four predeclared clocks. Per-clock decisions use the same current outcomes and fresh count."""
import torch
from stream_order import FULL,FIRST,STOP,ROOM,REF,Event,Stream

CHECK=tuple(range(2,STOP,2))
CLOCK=tuple(range(FIRST,STOP,2))
NAMES=('eight','shift','four','two')
RULES=((8,0,16),(8,4,16),(4,0,8),(2,0,4))
PILOT=16910
FORMAL=(('first',16100),('second',16196),('third',16292))


def budgets(t,fresh):
    assert t in CHECK and 0<=fresh<=FULL-ROOM-REF
    return [min(n,fresh//2) if t%period==phase else 0 for period,phase,n in RULES]


class CadenceOrder(Stream):
    def __init__(self,order,index,rank,early):
        assert early==32 and rank in (0,1)
        super().__init__(order,index,rank,0)
        self.early=early
        self.methods=NAMES

    def choose(self,t,age,z):
        assert self.i<len(CHECK) and t==CHECK[self.i]
        assert age.shape==(FULL,) and z.shape==(FULL,2) and z.dtype==torch.double
        pool=self.pool
        a=age[pool].long()
        assert (a>=0).all() and (a<=min(349,t)).all() and torch.isfinite(z[pool]).all()
        born=t-a
        assert (self.last[pool]<=born[:,None]).all()
        net=z[pool,1]
        ok=((a>=32)&(a<=128)&(net>0))[:,None]&(self.last[pool]!=born[:,None])
        fresh=int((a==0).sum())
        limits=budgets(t,fresh)
        rank=net.argsort(descending=True,stable=True)
        use=torch.zeros_like(ok)
        for j,n in enumerate(limits):
            if n:
                use[rank[ok[rank,j]][:n],j]=True
        assert not (use&~ok).any()
        self.last[pool]=torch.where(use,born[:,None],self.last[pool])
        take=use.sum(0).tolist()
        keep=use.any(-1)
        s=pool[keep]
        assert all(k<=n for k,n in zip(take,limits,strict=True))
        assert len(s)<=sum(take) and (self.cursor+len(s)<=ROOM if t>=FIRST else not self.cursor)
        d=self.order[REF+self.cursor:REF+self.cursor+(len(s) if t>=FIRST else 0)]
        self.i+=1
        self.cursor+=len(d)
        return Event(t,s,d,use[keep],a[keep],fresh,min(16,fresh//2),take)

    def finish(self):
        assert self.i==len(CHECK) and self.cursor<=ROOM
        return self.cursor
