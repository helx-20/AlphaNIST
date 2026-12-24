"""Attribute linear gradient savings to common prefix, suffix, and signed interaction."""
import torch
from cycle_expand import POLICY,transformed


def components(y,prefix,elapsed,w,center,scale=None):
    """Reconstruct full = suffix + prefix + interaction, bounded temporary buffers."""
    a,b=center
    assert y.shape==prefix.shape and y.shape[1:]==a.shape==b.shape
    assert elapsed.shape==w.shape==(len(y),)
    assert scale is None or scale.shape==a.shape
    out=[]
    for x,p,dt,u in zip(y.split(5),prefix.split(5),elapsed.split(5),w.split(5),strict=True):
        if not len(x):
            continue
        z=x.double()
        v=p.double()
        da=z-dt.double()[:,None]*a
        db=z-dt.double()[:,None]*b
        left=da-v
        right=db-v
        def inner(f,g):
            m=f*g
            if scale is not None:
                m=m*scale.square()
            return (u.double().square()/4)*m.sum(1)
        out.append(torch.stack([inner(da,db),inner(left,right),inner(v,v),inner(v,left+right)],1))
    if not len(out):
        return a.new_empty((0,4))
    result=torch.cat(out)
    assert torch.isfinite(result).all()
    assert (result[:,2]>=0.).all()
    err=(result[:,0]-result[:,1:].sum(1)).abs()
    assert (err<=1.e-10*(1.+result.abs().sum(1))).all()
    return result


def combined(tally,prefix,ref,src,dst,duration,weight,centers,spec,age):
    n=len(src)
    scale,key=spec
    assert key==POLICY and len(tally)==len(ref)+2*n
    base=tally[:len(ref)]
    diff=tally[len(ref):len(ref)+n]-tally[len(ref)+n:]
    dt=duration[src]-duration[dst]
    assert prefix.shape==diff.shape
    if age==32:
        assert not prefix.any()
    info={}
    for name,s in [('raw',None),('adam',scale)]:
        gain=components(diff,prefix,dt,weight[src],centers,s)
        q=dict(columns=['full','suffix','prefix','cross'],values=gain.tolist())
        if s is not None:
            value=transformed(base,duration[ref],weight[ref],*centers,s)
            assert torch.isfinite(value).all()
            q['reference']=float(value.sum())
        info[name]=q
    return info
