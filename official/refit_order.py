"""Four fixed-price arms on the same population. No quota across ages or tasks."""
import torch
from stream_order import Stream,Event,FULL,FIRST,CHECK,LIMIT,ROOM,REF

NAMES=('old32','old8','new32','new8')


class RefitOrder(Stream):
    columns=2
    layout=((32,0),(8,0),(32,1),(8,1))
    labels=NAMES

    def __init__(self,order,index,rank,early):
        assert early==8
        super().__init__(order,index,rank,early)
        self.methods=self.labels

    def choose(self,t,age,z):
        assert self.i<len(CHECK) and t==CHECK[self.i]
        assert age.shape==(FULL,) and z.shape==(FULL,self.columns) and z.dtype==torch.double
        pool=self.pool
        a=age[pool].long()
        assert (a>=0).all() and (a<=min(349,t)).all() and torch.isfinite(z[pool]).all()
        birth=t-a
        assert (self.last[pool]<=birth[:,None]).all()
        eligible=self.last[pool]!=birth[:,None]
        fresh=int((a==0).sum())
        k=min(LIMIT,fresh//2)
        use=torch.zeros_like(eligible)
        allowed=[]
        tied=[]
        ranks=z[pool].argsort(dim=0,descending=True,stable=True)
        for j,(low,key) in enumerate(self.layout):
            ranked=ranks[:,key]
            ok=eligible[:,j]&(a>=low)&(a<=128)
            cand=ranked[ok[ranked]]
            keep=cand[:k]
            positive=z[pool[keep],key]>0.
            use[keep[positive],j]=True
            allowed.append(len(cand))
            tied.append(bool(0<k<len(cand) and z[pool[cand[k-1]],key]==z[pool[cand[k]],key]))
        self.diag=dict(allowed=allowed,tied=tied)
        assert not (use&~eligible).any()
        self.last[pool]=torch.where(use,birth[:,None],self.last[pool])
        keep=use.any(-1)
        s=pool[keep]
        taken=use.sum(0).tolist()
        assert max(taken)<=k and len(s)<=sum(taken)<=4*k
        count=len(s) if t>=FIRST else 0
        d=self.order[REF+self.cursor:REF+self.cursor+count]
        self.cursor+=count
        self.i+=1
        assert self.cursor<=ROOM
        return Event(t,s,d,use[keep],a[keep],fresh,k,taken)
