"""Separate prefix and suffix before centering. Each row still has a single full backward pass."""
import torch
from boundary_order import EDGE,REFERENCE
from stream_order import FIRST,FULL
from stream_scores import Scores,totals


class BoundaryScores(Scores):
    def __init__(self,order,centers,scale):
        super().__init__(order,centers,scale)
        self.ref=order[:REFERENCE]
        self.prefix={}
        self.tail=[]

    def segment(self,t,*args):
        super().segment(t,*args)
        if t==FIRST:
            # There have been no forks. Every unclosed reference key has its whole
            # prefix in this first segment. Start the suffix sum from zero.
            assert not self.prefix and all(FIRST<=k//FULL<EDGE for k in self.carry)
            assert len(self.carry)<=len(self.ref)
            self.prefix,self.carry=self.carry,{k:torch.zeros_like(v) for k,v in self.carry.items()}

    def consume(self,keys,birth,span,w):
        y=super().consume(keys,birth,span,w)
        dt=torch.where(birth<EDGE,(birth+span-EDGE).clamp_min(0),0)
        active=torch.where(dt>0)[0]
        tail=torch.zeros(len(keys),2,dtype=torch.double)
        if len(active):
            assert (dt[active]<span[active]).all()
            tail[active.cpu()]=totals(y[active],dt[active],w[active],self.centers,self.scale)
            ids=[keys[j] for j in active.tolist()]
            prefix=torch.stack([self.prefix.pop(k) for k in ids]).to(y.device)
            y[active]+=prefix
        self.tail.append((dt.cpu(),tail))
        return y

    def breakdown(self):
        assert not self.prefix and len(self.tail)==len(self.baseline)
        dt=torch.cat([z[0] for z in self.tail]) if self.tail else torch.empty(0,dtype=torch.long)
        v=torch.cat([z[1] for z in self.tail]) if self.tail else torch.empty(0,2,dtype=torch.double)
        assert v.shape==(len(dt),2)
        return dict(after=dt,suffix=v)
