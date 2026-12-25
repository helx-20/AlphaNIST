"""Separate the measured suffix contribution from the GAE response of the shared prefix."""
import torch
from stream_scores import Scores,totals,accumulate


def prefix_rows(t,when,age,lanes,adv):
    assert len(when)%2==0 and torch.equal(when[::2],when[1::2])
    assert torch.equal(age[::2],age[1::2])
    clock=when[::2]
    idx=torch.where((clock>t)&(clock<t+32))[0]
    a,b=lanes[2*idx],lanes[2*idx+1]
    ticks=t+torch.arange(32,device=adv.device)
    active=(ticks[None,:]<clock[idx,None])&(ticks[None,:]>=clock[idx,None]-age[2*idx,None])
    # The copied prefix shares identical inputs, recorded actions and value estimates.
    coeff=(adv[:,a]-adv[:,b]).T*active
    return idx,a,coeff


class RefitScores(Scores):
    def __init__(self,order,centers,scale):
        super().__init__(order,centers,scale)
        self.prefix={}
        self.terms=[]

    def segment(self,t,actor,st,adv,age,slot,ratio,probe=None):
        ids,lane,c=prefix_rows(t,self.when,self.age,self.lanes,adv)
        if len(ids):
            keys=ids.tolist()
            assert not (set(keys)&self.prefix.keys())
            accumulate(actor,st,lane,c,keys,self.prefix,probe,full_backward=self.full_backward)
        super().segment(t,actor,st,adv,age,slot,ratio,probe)

    def audit_part(self,j,delta,dt,w):
        assert len(delta)==len(w)==len(dt)
        vec=[]
        clocks=self.when[2*j:2*(j+len(w)):2].tolist()
        for i in range(j,j+len(w)):
            p=self.prefix.pop(i,None)
            assert (p is None)==(clocks[i-j]%32==0)
            vec.append(p if p is not None else torch.zeros_like(delta[0],device='cpu'))
        prefix=torch.stack(vec).to(delta.device)
        suffix=delta-prefix
        y=totals(suffix,dt,w,self.centers,self.scale)/4.
        z=totals(prefix,torch.zeros_like(dt),w,self.centers,self.scale)/4.
        self.terms.append(torch.stack((y,z),2))

    def breakdown(self):
        assert not self.prefix
        x=torch.cat(self.terms) if self.terms else torch.empty((0,2,2),dtype=torch.double)
        assert x.shape==(len(self.weights),2,2)
        assert torch.isfinite(x).all() and (x[:,:,1]>=0.).all()
        return dict(parts=x)
