"""Frozen actor-only sibling comparison on unmodified shared-prefix GAE."""
import torch


def length(done,local,ids):
    # Include the first terminal transition. Ignore the replacement episode.
    assert done.ndim==2 and ids.ndim==1 and 0<=local<len(done) and done.dtype==torch.bool
    d=done[local:,ids]
    return 1+(~d[:-1]).long().cumprod(0).sum(0)


def portions(raw,events,done,weight):
    assert done.shape==weight.shape==raw.shape and raw.ndim==2
    first=torch.zeros_like(raw)
    swap=torch.zeros_like(raw)
    mask=torch.zeros_like(done)
    cost=[]
    for t,(s,d,w) in sorted(events.items()):
        assert t in (0,8,16,24) and s.shape==d.shape==w.shape and len(s)<=20
        both=torch.cat([s,d])
        assert len(both.unique())==len(both)
        if t:
            assert torch.all(done[t-1,d]) and not torch.any(done[t-1,s])
        assert torch.equal(weight[t,s],weight[t,d]) and torch.equal(weight[t,s],w/2)
        first[t,both]=raw[t,both]
        swap[t,both]=raw[t,torch.cat([d,s])]
        mask[t,both]=True
        cost.append([t,len(s),int(length(done,t,s).sum()),int(length(done,t,d).sum())])
    assert int(mask.sum())==sum(2*x[1] for x in cost)
    assert torch.equal(raw[mask],first[mask])
    return first,swap,mask,cost


def variants(raw,adv,first,swap,mask):
    def z(x,ref):
        return (x-ref.mean())/(ref.std()+1.e-8)
    base=z(raw,raw)
    assert torch.equal(base,adv)
    change=raw-.5*swap
    frozen=z(change,raw)
    new=z(change,change)
    assert torch.equal(frozen[~mask],adv[~mask])
    assert torch.equal(change[~mask],raw[~mask])
    return dict(original=base,fixed=frozen,updated=new,raw=raw,first=first,swap=swap)
