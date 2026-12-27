"""Frozen, row-wise shrinkage defined before looking at the evaluation vectors."""
from math import prod,isfinite
import torch

NAMES=('moment','history')


def projection(direction,shapes):
    assert direction.ndim==1 and direction.dtype==torch.double
    assert torch.isfinite(direction).all()
    assert sum(map(prod,shapes))==direction.numel()
    norms=[]
    for d,shape in zip(direction.split([prod(t) for t in shapes]),shapes,strict=True):
        assert len(shape) in (1,2) and all(x>0 for x in shape)
        if len(shape)==1:
            norms.append(None)
            continue
        mat=d.reshape(shape)
        norm=mat.norm(dim=-1,keepdim=True)
        zero=norm==0
        assert not (zero.flatten()&(mat!=0.).any(1)).any()
        u=mat/norm.masked_fill(zero,1.)
        assert torch.isfinite(u).all()
        norms.append((u,zero.view(1,-1,1)))
    return tuple(norms)


def reduce_rows(x,shapes,axis):
    assert x.ndim==2 and x.dtype==torch.double
    u=torch.empty_like(x)
    sizes=list(map(prod,shapes))
    for y,z,item in zip(x.split(sizes,1),u.split(sizes,1),axis,strict=True):
        if item is None:
            z.copy_(y)
            continue
        unit,zero=item
        a=y.reshape(len(x),*unit.shape)
        b=z.view(a.shape)
        b.copy_(a)
        b.mul_(.25)
        b.addcmul_((a*unit).sum(-1,keepdim=True),unit,value=.75)
        b.copy_(torch.where(zero,a,b))
    assert torch.isfinite(u).all()
    return u


def offdiag(x,z):
    assert x.shape==z.shape and x.ndim==2 and len(x)>1
    return float(x.sum(0)@z.sum(0)-(x*z).sum())


def factor(s,b):
    assert isfinite(s) and isfinite(b)
    good=s>0 and b>0
    return dict(a_sum=s,b_sum=b,fallback=not good,alpha=min(4.,max(1.,s/b)) if good else 1.)


def calibrate(x,shapes,moment):
    assert len(x)==96 and x.shape[1:]==moment.shape
    assert torch.isfinite(x).all() and x.dtype==torch.double
    pieces=x.chunk(4,0)
    axes=projection(moment,shapes)
    out=[]
    for i,m in enumerate(pieces):
        unseen=sum(part.sum(0) for j,part in enumerate(pieces) if j!=i)
        alt=projection(unseen,shapes)
        out.append([offdiag(m,m),offdiag(m,reduce_rows(m,shapes,axes)),
                    offdiag(m,reduce_rows(m,shapes,alt))])
    a,b,c=map(sum,zip(*out,strict=True))
    return dict(folds=out,moment=factor(a,b),history=factor(a,c))


def grams(x,shapes,moment,history,law,scales,block=32768):
    """Return (xx,xm,mm,xh,hh) in each metric. Transform in raw coordinates first."""
    assert x.dtype==moment.dtype==history.dtype==scales.dtype==torch.double
    assert x.ndim==2 and x.shape[1:]==moment.shape==history.shape==scales.shape
    assert torch.isfinite(x).all() and torch.isfinite(scales).all() and (scales>0).all()
    assert block>0 and len(x)>=2
    g=torch.zeros(2,5,len(x),len(x),dtype=torch.double)
    for j,(tag,d) in enumerate(zip(NAMES,(moment,history),strict=True)):
        axis=projection(d,shapes)
        z=torch.empty_like(x)
        for i in range(0,len(x),8):
            z[i:i+8]=reduce_rows(x[i:i+8],shapes,axis)
        z.mul_(law[tag]['alpha'])
        for i in range(0,x.shape[1],block):
            sl=slice(i,i+block)
            u=x[:,sl].contiguous()
            v=z[:,sl].contiguous()
            for k in (0,1):
                if k:
                    u=u*scales[sl]
                    v=v*scales[sl]
                if j==0:
                    g[k,0].addmm_(u,u.T)
                g[k,1+2*j].addmm_(u,v.T)
                g[k,2+2*j].addmm_(v,v.T)
        del z
    assert torch.isfinite(g).all()
    return g.numpy()
