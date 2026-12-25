"""Nested lists in one fixed candidate pool. Branches never rank actions."""
from pathlib import Path
import torch
from cycle_rule import FULL,REF,Allocation
from cycle_factor import Endpoints
from fork_head import merit
from whole_adam import extract,POLICY
from hashlib import sha256

CAPS=(24,48,96)
RULES=tuple('top'+str(k) for k in CAPS)


def columns(origin,pred):
    return merit(pred,origin)[:,None]


def select(order,alive,score,estimate):
    assert order.shape==alive.shape==estimate.shape==(FULL,)
    assert order.dtype==torch.long and alive.dtype==torch.bool
    assert score.shape==(FULL,1) and score.dtype==torch.double
    torch._assert_async((order.sort().values==torch.arange(FULL,device=order.device)).all(),'order')
    torch._assert_async((torch.isfinite(score)&(score>0)).all(),'score')
    pool=order[2*REF:]
    eligible=pool[alive[pool]]
    rank=eligible[torch.argsort(score[eligible,0],descending=True,stable=True)[:CAPS[-1]]]
    # Keep transfer order source-sorted as for the previous union.
    src,ix=rank.sort()
    use=torch.stack([ix<k for k in CAPS],1)
    dst=order[REF:REF+len(src)]
    assert len(src)<=REF and len(src)==min(len(eligible),CAPS[-1])
    return Allocation(src,dst,use,len(eligible),estimate[src])


def denominator(file,actor,device,*,policy=POLICY,**expected):
    assert sha256(Path(file).read_bytes()).hexdigest()==policy
    s=extract(torch.load(file,map_location='cpu',weights_only=True),**expected)
    names=tuple((k,v.shape) for k,v in actor.named_parameters() if v.requires_grad)
    assert names==tuple(zip(s.names,s.shapes,strict=True))
    bias=1.-s.b2**(s.step+1)
    scale=1./((s.v*s.b2/bias).sqrt()+s.eps)
    assert scale.min()>0 and scale.max()<=1./s.eps
    assert sha256(Path(file).read_bytes()).hexdigest()==policy
    return scale.to(device=device),policy


def transformed(vectors,time,weight,left,right,scale):
    assert vectors.ndim==2 and left.shape==right.shape==scale.shape==vectors.shape[1:]
    assert (len(vectors),)==time.shape==weight.shape
    assert scale.dtype==torch.double and left.dtype==right.dtype==scale.dtype
    if not len(vectors):
        return scale.new_empty(0)
    pieces=[]
    for y,dt,w in zip(vectors.split(6),time.split(6),weight.split(6),strict=True):
        a=y.double()
        d=dt.double()[:,None]
        core=(a-d*left)*(a-d*right)
        pieces.append((core*scale.square()).sum(1)*w.double().square())
    return torch.cat(pieces)


def linear_view(y,ref,src,dst,duration,origin,center,spec):
    n=len(src)
    scale,key=spec
    assert key==POLICY and len(ref)==REF and len(y)==REF+2*n
    baseline=transformed(y[:REF],duration[ref],origin[ref],*center,scale)
    pair=y[REF:REF+n]-y[REF+n:]
    extra=transformed(pair,duration[src]-duration[dst],origin[src],*center,scale)/4.
    assert torch.isfinite(baseline).all() and torch.isfinite(extra).all()
    return dict(reference=float(baseline.sum()),gains=extra.tolist(),policy=key,
                lo=float(scale.min()),hi=float(scale.max()))
