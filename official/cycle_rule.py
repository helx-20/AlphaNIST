"""One decision at a 32-step boundary. No action ranking or test data."""
from typing import NamedTuple
import torch

TIMES=(32,64,96,128)
METHODS=('random','mixture','weighted','duration')
BINS=(.01,.03,.1,.3,.6)
FULL=4096
REF=128
POP=FULL-2*REF
MAX=24


class Allocation(NamedTuple):
    source:torch.Tensor
    destination:torch.Tensor
    use:torch.Tensor
    eligible:int
    estimated:torch.Tensor


def length_fit(values,prob,left):
    """Fit separately at each time on active first episodes only."""
    x,p,t=[z.double().flatten().cpu() for z in (values,prob,left)]
    assert x.shape==p.shape==t.shape and len(x) and torch.isfinite(torch.stack((x,p,t))).all()
    assert t.min()>=1 and t.max()<=350 and p.min()>=0 and p.max()<=1
    boundaries=torch.quantile(x,torch.arange(1,32,dtype=torch.double)/32.)
    risks=torch.tensor(BINS,dtype=torch.double)
    v=torch.bucketize(x,boundaries)
    ix=v*6+torch.bucketize(p,risks)
    count=torch.bincount(ix,minlength=32*6).reshape(32,6)
    total=torch.bincount(ix,weights=t,minlength=32*6).reshape(32,6)
    perbin=total.sum(1)/count.sum(1).clamp_min(1)
    prior=torch.where(count.sum(1)>0,perbin,t.mean())
    estimate=(total+32*prior[:,None])/(count+32)
    assert torch.isfinite(estimate).all() and 1.-1.e-12<=estimate.min()<=estimate.max()<=350.+1.e-12
    return dict(value=boundaries,risk=risks,count=count,total=total,estimate=estimate)


def lengths(table,value,p):
    y=torch.bucketize(value.double().contiguous(),table['value'])
    j=torch.bucketize(p.double().contiguous(),table['risk'])
    return table['estimate'][y,j]


def select(order,alive,origin,mixture,prob,estimate,*,learned=None):
    """Order is a random permutation drawn before reset. Reserve disjoint references and destinations."""
    assert order.shape==alive.shape==origin.shape==mixture.shape==prob.shape==estimate.shape==(FULL,)
    assert alive.dtype==torch.bool and order.dtype==torch.long
    torch._assert_async((order.sort().values==torch.arange(FULL,device=order.device)).all(),'invalid permutation')
    torch._assert_async(((prob>=0)&(prob<=1)&(origin>0)&(origin<2.097)&(estimate>0)&
                         (mixture>=0)&(mixture<=1)&torch.isfinite(estimate)).all(),'invalid fork score')
    candidates=order[2*REF:]
    active=candidates[alive[candidates]]
    n=min(len(active),MAX)
    score=origin.double().square()*prob.double()*(1.-prob.double())
    costed=score/estimate.double().clamp_min(8.)
    lists=[active[:n]]
    second=mixture
    if learned is not None:
        assert learned.shape==mixture.shape
        torch._assert_async((torch.isfinite(learned)&(learned>=0)).all(),'invalid learned score')
        second=learned
    for z in (second,score,costed):
        lists.append(active[z[active].argsort(stable=True,descending=True)[:n]])
    names=torch.stack(lists,1)
    source=names.flatten().unique(sorted=True)
    used=(source[:,None,None]==names[None]).any(1)
    destination=order[REF:REF+len(source)]
    assert n<=len(source)<=4*n<=REF
    torch._assert_async((used.sum(0)==n).all(),'wrong quota')
    return Allocation(source,destination,used,len(active),estimate[source])


def mask(length,done):
    """The emitted mask includes the first terminal step, never the next episode."""
    assert done.ndim==2 and length.shape==done[0].shape and length.dtype==torch.bool
    d=done.long().cumsum(0)
    return ((d-done.long())==0)&length[None],length&(d[-1]==0)


def centered(y,t,w,a,b):
    """Float64 reduction, bounded temporary allocations; inputs are original unweighted sums."""
    assert y.ndim==2 and a.ndim==b.ndim==1 and a.shape==b.shape==y[0].shape
    assert t.shape==w.shape==(len(y),)
    out=[]
    for v,u,k in zip(y.split(8),t.split(8),w.split(8),strict=True):
        z=v.double()
        u=u.double()[:,None]
        out.append(k.double().square()*((z-u*a)*(z-u*b)).sum(1))
    return torch.cat(out)
