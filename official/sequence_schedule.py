"""Ordered, arm-specific admission, with different destinations at different ages."""
from typing import NamedTuple
import numpy as np
import torch

FULL=4096
REF=128
ROOM=576
POP=FULL-REF-ROOM
TIMES=(32,64,96,128)
PLANS=('even','tilt','early')
CAPS=((48,48,48,48),(96,48,24,24),(72,48,24,24))


def early_choice(stats):
    assert stats['primary']==[8,16,24] and stats['seed']==768182 and stats['reps']==10000
    if stats['critical'] is None:
        assert stats['approved'] is None
        return 0
    assert np.isfinite(stats['critical']) and stats['critical']>0.
    upper={}
    for t in stats['primary']:
        z=stats['estimates'][str(t)]['raw']['ratio']
        assert z['defined'] and not z['invalid'] and z['se']>0.
        np.testing.assert_allclose(z['joint'],z['value']+stats['critical']*z['se']*np.array([-1.,1.]),
                                   rtol=1.e-10,atol=1.e-13)
        upper[t]=z['joint'][1]
    good=[t for t in upper if upper[t]<0.]
    assert good==stats['approved']
    return min(good,key=lambda t:(upper[t],t)) if good else 0


def phases(early):
    assert early in (0,8,16,24)
    return (early,)+TIMES if early else TIMES


def quota(early,age):
    assert age in phases(early)
    if age==early:
        return (0,0,24)
    return tuple(plan[TIMES.index(age)] for plan in CAPS[:(3 if early else 2)])


def union_bound(early):
    # At 32, the tilted plan takes the first 96. Even takes just its first 48.
    # Early skips at most 24 previous picks, hence 72 selections stay in that 96.
    # Afterwards use the sum of the quotas regardless of overlap or attrition.
    assert quota(early,32)==((48,96,72) if early else (48,96))
    first=sum(quota(early,early)) if early else 0
    assert first in (0,24) and (not early or 72+first<=96)
    cap=first+96+sum(sum(quota(early,t)) for t in TIMES[1:])
    assert 0<cap<=ROOM
    return cap


class Pick(NamedTuple):
    source:torch.Tensor
    destination:torch.Tensor
    use:torch.Tensor
    available:tuple
    selected:tuple


class Admission:
    def __init__(self,order,early):
        assert order.dtype==torch.long and order.shape==(FULL,)
        assert torch.equal(order.sort().values,torch.arange(FULL,device=order.device))
        self.early=early
        self.times=phases(early)
        self.plans=PLANS[:(3 if early else 2)]
        self.seen=torch.zeros((FULL,len(self.plans)),dtype=torch.bool,device=order.device)
        self.order=order
        self.cursor=0
        self.i=0
        self.last=None

    def choose(self,age,alive,score):
        assert self.i<len(self.times) and self.times[self.i]==age
        assert alive.dtype==torch.bool and score.dtype==torch.double
        assert alive.shape==score.shape==(FULL,) and torch.isfinite(score).all()
        pool=self.order[REF+ROOM:]
        if self.last is not None:
            assert not (alive[pool]&~self.last).any()
        self.last=alive[pool].clone()
        eligible=pool[self.last]
        ranked=eligible[score[eligible].argsort(descending=True,stable=True)]
        use=torch.zeros_like(self.seen)
        offered=[]
        selected=[]
        for j,n in enumerate(quota(self.early,age)):
            left=ranked[~self.seen[ranked,j]]
            use[left[:n],j]=True
            offered.append(len(left))
            selected.append(min(n,len(left)))
        s=ranked[use[ranked].any(-1)]
        assert self.cursor+len(s)<=union_bound(self.early) and not (use&self.seen).any()
        d=self.order[REF+self.cursor:REF+self.cursor+len(s)]
        self.seen|=use
        self.cursor+=len(s)
        self.i+=1
        assert use.sum(0).tolist()==selected
        return Pick(s,d,use[s],tuple(offered),tuple(selected))

    def finish(self):
        assert self.i==len(self.times) and self.cursor<=ROOM
        count=self.seen.sum(0)
        assert (count<=192).all() and count.sum()>=self.cursor
        return count.tolist()
