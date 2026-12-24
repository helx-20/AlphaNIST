"""A frozen, same-denominator comparison of weighting and predicted gradient diversity."""
import torch
from cycle_rule import FULL,MAX,REF,Allocation

RULES=('random','time','weight','gain','joint')
FLAGS=('abnormal','assembly_contact_force','oob','success','time_out')


def columns(origin,pred):
    assert origin.shape==(FULL,) and pred.shape==(FULL,2)
    assert origin.device==pred.device and pred.dtype==torch.double
    torch._assert_async(((origin>0)&(origin<2.097)).all(),'invalid origin')
    torch._assert_async((torch.isfinite(pred)&(pred>0)).all(),'invalid fit')
    w=origin.double().square()
    g=pred[:,0]
    d=pred[:,1].clamp_min(8.)
    return torch.stack((1./d,w/d,g/d,g*w/d),dim=1)


def select(order,alive,score,estimate):
    assert order.shape==alive.shape==estimate.shape==(FULL,)
    assert order.dtype==torch.long and alive.dtype==torch.bool
    assert score.shape==(FULL,len(RULES)-1) and score.dtype==torch.double
    torch._assert_async((order.sort().values==torch.arange(FULL,device=order.device)).all(),'order')
    torch._assert_async((torch.isfinite(score)&(score>0)).all(),'score')
    pool=order[2*REF:]
    eligible=pool[alive[pool]]
    k=min(MAX,len(eligible))
    ix=score[eligible].argsort(dim=0,stable=True,descending=True)[:k]
    ids=torch.cat((eligible[:k,None],eligible[ix]),1)
    src=ids.flatten().unique(sorted=True)
    use=(src[:,None,None]==ids[None]).any(1)
    dst=order[REF:REF+len(src)]
    assert k<=len(src)<=len(RULES)*k<=REF
    torch._assert_async((use.sum(0)==k).all(),'quota')
    return Allocation(src,dst,use,len(eligible),estimate[src])


class Endpoints:
    """Only pairs in the selected union, from the first independent action to first done."""
    def __init__(self,src,dst):
        self.lanes=torch.stack((src,dst),1)
        self.length=torch.zeros_like(self.lanes)
        self.bits=torch.zeros((*self.lanes.shape,len(FLAGS)),device=src.device,dtype=torch.bool)

    def step(self,term,done):
        live=~self.bits.any(-1)
        ends=done.flatten()[self.lanes].bool()
        flags=torch.stack([term(k) for k in FLAGS],dim=1)[self.lanes].bool()
        torch._assert_async((~live|(flags.any(-1)==ends)).all(),'missing or stale termination flags')
        self.bits|=flags&(live&ends)[...,None]
        self.length+=live.long()

    def close(self,age,duration):
        assert self.bits.any(-1).all()
        assert torch.equal(self.length,duration[self.lanes]-age)
        return dict(flags=list(FLAGS),terminal=self.bits.cpu(),steps=self.length.cpu())
