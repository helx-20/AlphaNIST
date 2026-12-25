"""One PPO boundary, all positive ranks measured before assigning stochastic capacity."""
import torch
from stream_order import Stream,Event,FULL,FIRST,STOP,ROOM,REF

NAMES=('high',)
PILOT=24910
FORMAL=(('First',24100),('Second',24196),('Third',24292))
EDGE=384
CHECK=CLOCK=(EDGE,)
REFERENCE=640
CAP=128
assert EDGE==FIRST+32==STOP-32 and REFERENCE+CAP==ROOM+REF


class BoundaryOrder(Stream):
    save_values=True

    def __init__(self,order,index,rank,early,*,source):
        assert source=='new8' and early==8
        super().__init__(order,index,rank,early)
        self.methods=NAMES

    def choose(self,t,age,z):
        assert t==EDGE and self.i==0
        assert age.shape==(FULL,) and z.shape==(FULL,2) and z.dtype==torch.double
        a=age[self.pool].long()
        y=z[self.pool,1]
        assert (a>=0).all() and (a<=349).all() and torch.isfinite(y).all()
        active=(a>=self.early)&(a<=EDGE-FIRST)
        hi=torch.where(active&(y>0.))[0]
        ranked=hi[y[hi].argsort(descending=True,stable=True)]
        take=ranked[:CAP]
        s=self.pool[take]
        fresh=int((a==0).sum())
        self.cursor=n=len(s)
        self.i=1
        self.diag=dict(positive=len(hi),negative=int((active&(y<=0.)).sum()),
                       tied=bool(n and n<len(hi) and y[ranked[n-1]]==y[ranked[n]]))
        return Event(t,s,self.order[REFERENCE:REFERENCE+n],s.new_ones((n,1),dtype=torch.bool),
                     a[take],fresh,CAP,[n])

    def finish(self):
        assert self.i==1 and 0<=self.cursor<=CAP
        return self.cursor
