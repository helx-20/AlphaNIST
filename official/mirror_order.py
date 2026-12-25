"""Cap32 only. Standby roles are randomized independently from nominations and policy samples."""
import numpy as np
import torch
from stream_order import Stream,Event,CHECK,FULL,FIRST,REF,ROOM

FORMAL=(('First',21100),('Second',21196),('Third',21292))
PILOT=21910
NAMES=('opposite','independent','ac')
MAX=32


def swap_bits(index,rank):
    assert rank in (0,1)
    return np.random.default_rng(7700000+index*20+rank+7).integers(0,2,ROOM//2,dtype=np.uint8)


class MirrorOrder(Stream):
    def __init__(self,order,index,rank,early,*,source):
        super().__init__(order,index,rank,0)
        assert early==8 and source=='new8'
        self.methods=NAMES
        self.last=self.last[:,0].clone()
        self.coin=torch.as_tensor(swap_bits(index,rank),device=order.device).long()

    def choose(self,t,age,z):
        assert self.i<len(CHECK) and t==CHECK[self.i]
        assert age.shape==(FULL,) and z.shape==(FULL,2) and z.dtype==torch.double
        pool=self.pool
        a=age[pool].long()
        y=z[pool,1]
        assert (a>=0).all() and (a<=min(349,t)).all() and torch.isfinite(y).all()
        born=t-a
        assert (self.last[pool]<=born).all()
        legal=(a>=8)&(a<=128)&(self.last[pool]!=born)
        fresh=int((a==0).sum())
        k=min(MAX,fresh//2)
        rank=y.argsort(descending=True,stable=True)
        able=rank[legal[rank]]
        hit=able[:k]
        hit=hit[y[hit]>0].sort().values
        s=pool[hit]
        self.last[s]=born[hit]
        n=len(s)
        start=self.cursor
        self.cursor+=n if t>=FIRST else 0
        self.i+=1
        assert 0<=n<=k and self.cursor<=ROOM//2
        coins=self.coin[start:self.cursor]
        lane=torch.arange(start,self.cursor,device=pool.device)*2+REF
        d=self.order[torch.stack((lane+coins,lane+1-coins),1).flatten()]
        self.diag=dict(eligible=len(able),tied=bool(0<k<len(able) and y[able[k]]==y[able[k-1]]),
                       coins=coins.cpu())
        use=torch.ones(n,len(NAMES),dtype=torch.bool,device=pool.device)
        return Event(t,s.repeat_interleave(2),d,use,a[hit].repeat_interleave(2),fresh,k,[n]*len(NAMES))


def triple(p):
    assert not len(p.source)%2 and p.source.shape==p.destination.shape==p.ages.shape
    assert torch.equal(p.source[::2],p.source[1::2]) and torch.equal(p.ages[::2],p.ages[1::2])
    return torch.stack((p.source[::2],p.destination[::2],p.destination[1::2]),1)
