"""Make a fresh copy of a donor archive for each independent pool. No live votes or RNG copied."""
import torch
from clock_index import Index,BACK,COIN


class Prefix(Index):
    def __init__(self,n,slots,device,seed,prefix):
        super().__init__(n,slots,device,seed,True)
        self.prefix=prefix
        self.available=torch.zeros((),device=device,dtype=torch.long)

    def pick(self,slot,ids):
        self.available.add_((self.clock[slot]>BACK).sum())
        return super().pick(slot,ids)

    def put(self,tick,slot,age,unsafe):
        return super().put(tick+self.prefix,slot,age,unsafe)


def snapshot(rec,ticks):
    from target_training import fingerprint
    b=rec.bank
    assert rec.calls==ticks and b.prefix==0 and b.adapt and b.pending is None
    ids=torch.where(b.clock>BACK)[0]
    state=rec.cache[b.pointer[ids].cpu()]
    assert len(ids)>0 and (b.src[ids]>=0).all() and b.src.max()<ticks*b.n
    assert b.pointer[ids].unique().numel()==len(ids)
    assert (b.pointer[ids]>=0).all() and b.pointer[ids].max()<b.next_free
    assert torch.isfinite(state).all() and state.shape[:2]==(len(ids),3)
    assert (state[:,:,72].long()==ids.cpu()[:,None]).all()
    assert (state[:,:,73].long()+torch.tensor([2,4,8])==b.clock[ids].cpu()[:,None]).all()
    assert (b.clock<=350).all() and (b.clock>=0).all()
    assert ((b.lead==2)|(b.lead==4)|(b.lead==8)).all()
    items=(b.src.clone(),b.clock.clone(),b.lead.clone(),ids,state)
    return dict(ticks=ticks,items=items,digest=fingerprint(items))


def install(rec,arch):
    from target_training import fingerprint
    b=rec.bank
    src,clock,lead,ids,state=arch['items']
    assert arch['ticks']==b.prefix and rec.calls==0 and not b.log and not len(b.next)
    assert not b.offset.any() and not (b.clock>0).any() and (b.src==-1).all() and b.next_free==0
    assert (b.owner==b.n).all() and (b.live==-1).all() and not b.decides.any()
    assert (b.pointer==-1).all() and not b.chosen.any() and b.pending is None
    assert torch.equal(ids,torch.where(clock>BACK)[0])
    b.src.copy_(src)
    b.clock.copy_(clock)
    b.lead.copy_(lead)
    # Superseded or invalid slots do not need their old storage reserved.
    b.next_free=len(ids)
    b.pointer[ids]=torch.arange(len(ids),device=ids.device)
    rec.cache[:len(ids)]=state
    assert fingerprint([b.src,b.clock,b.lead,ids,rec.cache[b.pointer[ids].cpu()]])==arch['digest']


def finish(helper,ticks,requests,count,arch):
    from target_training import fingerprint
    prefix=helper.bank.prefix
    size=helper.bank.n
    z=helper.end(ticks)
    helper.p.mu.copy_(helper.mu)
    helper.p.friction.copy_(helper.friction)
    log=z.pop('rows')
    z['max_error']=float(z['max_error'].max())
    z['moves']=z['moves'].tolist()
    ids=log[:,0].long()
    use=log[:,1]>0
    assert len(ids)==count and ((ids>=0)==use).all() and ((log[:,2]>0)==use).all()
    assert z['adaptive'] and z['count']==int(use.sum()) and 0<z['count']<=int(helper.bank.available)
    t=requests[size:,0].cpu().long()//size
    assert (ids[use]//size<prefix+t[use]-1).all()
    from_warm=int((use&(ids<prefix*size)).sum())
    detail=dict(recovery=z,available=int(helper.bank.available),from_warm=from_warm,
                from_batch=z['count']-from_warm,events=fingerprint([log]),left=helper.leftover(),
                valid=int((helper.bank.clock>BACK).sum()))
    if arch is not None:
        assert fingerprint(arch['items'])==arch['digest'] and prefix==arch['ticks']
        assert from_warm>0
    return detail
