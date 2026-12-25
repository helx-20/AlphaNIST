"""Evaluate four access rules on the same unsplit lanes, with dedicated reference and standby rows."""
import torch
from stream_order import FULL,REF,ROOM,FIRST,STOP,Event,Stream

NAMES=('half','open','dense','large')
PILOT=23910
FORMAL=(('First',23100),('Second',23196),('Third',23292))
REFERENCE=128
SPACE=REF+ROOM-REFERENCE
LAST=FIRST+32
CHECK=tuple(range(4,LAST,4))
CLOCK=tuple(range(FIRST,LAST,4))
assert FIRST%32==0 and LAST<=STOP and len(CLOCK)==8
assert SPACE==640==4*(32+32+64)+8*16


def budgets(t,n):
    assert t in CHECK and 0<=n<=FULL
    if t%8:
        return [0,0,16,0],[0,0,min(16,n//2),0]
    return [32,32,16,64],[min(32,n//2),min(32,n),min(16,n//2),min(64,n)]


def new_count(extra):
    # Reference births remain on the original 64-tick window. Only count candidates in the first half.
    when,lane=extra['resets'][:,0].long().div(FULL,rounding_mode='floor'),extra['resets'][:,0].long()%FULL
    candidate=torch.zeros(FULL,dtype=torch.bool)
    candidate[extra['order'][REF+ROOM:]]=True
    return int((candidate[lane]&(when>=FIRST)&(when<LAST)).sum())


class LoanOrder(Stream):
    def __init__(self,order,index,rank,early,*,source):
        assert source=='new8' and early==8 and rank in (0,1)
        super().__init__(order,index,rank,0)
        self.methods=NAMES
        self.plan=[0]*4

    def choose(self,t,age,z):
        assert self.i<len(CHECK) and t==CHECK[self.i]
        assert age.shape==(FULL,) and z.shape==(FULL,2) and z.dtype==torch.double
        pool=self.pool
        a=age[pool].long()
        y=z[pool,1]
        assert (a>=0).all() and (a<=min(349,t)).all() and torch.isfinite(y).all()
        born=t-a
        last=self.last[pool]
        assert (last<=born[:,None]).all()
        fresh=int((a==0).sum())
        plan,limits=budgets(t,fresh)
        free=last!=born[:,None]
        active=(a>=8)&(a<=128)
        order=y.argsort(descending=True,stable=True)
        use=torch.zeros_like(free)
        eligible=[]
        ties=[]
        for i,n in enumerate(limits):
            ranks=order[(free[:,i]&active)[order]]
            eligible.append(len(ranks))
            ties.append(bool(0<n<len(ranks) and y[ranks[n-1]]==y[ranks[n]]))
            take=ranks[:n]
            use[take[y[take]>0],i]=True
        seen=~free|use
        for i,j in ((0,1),(1,3)):
            assert not ((~free[:,i]&free[:,j])|(seen[:,i]&~seen[:,j])).any()
        self.last[pool]=torch.where(use,born[:,None],last)
        counts=use.sum(0).tolist()
        assert all(k<=lim for k,lim in zip(counts,limits,strict=True))
        self.diag=dict(plan=plan,limits=limits,eligible=eligible,ties=ties)
        if t>=FIRST:
            self.plan=[a+b for a,b in zip(self.plan,plan,strict=True)]
        mask=use.any(1)
        s=pool[mask]
        n=len(s) if t>=FIRST else 0
        stop=self.cursor+n
        assert len(s)<=sum(counts) and stop<=sum(self.plan)<=SPACE
        d=self.order[REFERENCE+self.cursor:REFERENCE+stop]
        self.i+=1
        self.cursor=stop
        return Event(t,s,d,use[mask],a[mask],fresh,min(64,fresh),counts)

    def finish(self):
        assert self.i==len(CHECK) and self.cursor<=SPACE
        assert self.plan==[128,128,128,256]
        return self.cursor
