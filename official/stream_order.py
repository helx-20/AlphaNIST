"""Order mixed-age candidates before action sampling, one history per counterfactual rule."""
import torch
from typing import NamedTuple

FULL=4096
REF=256
ROOM=512
POP=3328
LIMIT=16
FIRST=352
STOP=416
END=768
CLOCK=tuple(range(FIRST,STOP,8))
CHECK=tuple(range(8,STOP,8))
WINDOWS=((32,39),(64,71),(96,103),(121,128))
PENALTY=89.64052278119091


def arms(early):
    assert early in (0,8,16,24)
    return ('global','windows','tilt','early' if early else 'price')


def slots(k,t,index,rank,pattern):
    assert rank in (0,1) and t in CHECK and 0<=k<=LIMIT and len(pattern)==8
    shift=(t//32+index+4*rank)%8
    return tuple(pattern[(j+shift)%8] for j in range(k))


def score(pred,w):
    assert pred.shape==(FULL,2) and pred.dtype==torch.double and w.shape==(FULL,)
    torch._assert_async(((w>0)&(w<2.097)).all(),'invalid weight')
    torch._assert_async((torch.isfinite(pred)&(pred>0)).all(),'invalid prediction')
    g=w.double().square()*pred[:,0]
    d=pred[:,1]
    return torch.stack((g/d.clamp_min(8.),g-PENALTY*d),1)


class Event(NamedTuple):
    tick:int
    source:torch.Tensor
    destination:torch.Tensor
    membership:torch.Tensor
    ages:torch.Tensor
    fresh:int
    k:int
    taken:list


class Stream:
    def __init__(self,order,index,rank,early):
        assert order.shape==(FULL,) and order.dtype==torch.long
        assert torch.equal(order.sort().values,torch.arange(FULL,device=order.device))
        self.order=order
        self.pool=order[REF+ROOM:].sort().values
        self.last=order.new_full((FULL,4),-1)
        self.cursor=0
        self.index=index
        self.rank=rank
        self.early=early
        self.methods=arms(early)
        self.i=0

    def choose(self,t,age,z):
        assert self.i<len(CHECK) and t==CHECK[self.i]
        assert age.shape==(FULL,) and z.shape==(FULL,2) and z.dtype==torch.double
        pool=self.pool
        a=age[pool].long()
        assert (a>=0).all() and (a<=min(349,t)).all() and torch.isfinite(z[pool]).all()
        born=t-a
        unseen=(self.last[pool]!=born[:,None])
        assert (self.last[pool]<=born[:,None]).all()
        active=(a>=32)&(a<=128)
        windows=[(a>=lo)&(a<=hi) for lo,hi in WINDOWS]
        fresh=int((a==0).sum())
        k=min(LIMIT,fresh//2)
        use=torch.zeros_like(unseen)
        ranks=z[pool].argsort(dim=0,descending=True,stable=True)
        def take(j,filt,n,price=False):
            if n==0:
                return
            r=ranks[:,int(price)]
            ok=unseen[:,j]&filt
            use[r[ok[r]][:n],j]=True
        take(0,active,k)
        take(1,torch.stack(windows).any(0),k)
        tickets=slots(k,t,self.index,self.rank,(1,2,1,3,1,2,1,4))
        for h,mask in enumerate(windows,1):
            take(2,mask,tickets.count(h))
        if self.early:
            r=slots(k,t,self.index,self.rank,(1,0,0,0,0,0,0,0))
            take(3,active,r.count(0))
            take(3,(a>=self.early)&(a<self.early+8),r.count(1))
        else:
            take(3,active&(z[pool,1]>0),k,True)
        assert not (use&~unseen).any()
        self.last[pool]=torch.where(use,born[:,None],self.last[pool])
        keep=use.any(-1)
        s=pool[keep]
        taken=use.sum(0).tolist()
        assert max(taken)<=k and len(s)<=sum(taken)<=4*k
        d=self.order[REF+self.cursor:REF+self.cursor+(len(s) if t>=FIRST else 0)]
        self.cursor+=len(d)
        self.i+=1
        assert self.cursor<=ROOM
        return Event(t,s,d,use[keep],a[keep],fresh,k,taken)

    def finish(self):
        assert self.i==len(CHECK) and self.cursor<=ROOM
        return self.cursor
