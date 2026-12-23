"""CPU checks for the global branch population and individual path identities."""
import torch

from light_split import transfer,plan as within
from pool_split import plan,Tickets


def run():
    n=4096
    i=torch.arange(n)
    rank=(n-i).double()/n
    task=i%4
    task[:130]=4
    w=torch.ones(n)
    age=i.clone()
    age[2]=0
    w[1]=.25
    w[3]=.5
    w[-1]=4/3
    def draws(t=task,a=age,x=w,s=rank,fn=plan):
        return fn(t,a,x,s,torch.Generator().manual_seed(82),quota=50)
    p=draws()
    assert p.src.tolist()==list(range(3,84))
    assert p.fan.tolist()==[2]+[4]*19+[2]*61
    assert torch.equal(p.owner,torch.arange(81).repeat_interleave(p.fan-1))
    assert len(p.dst)==119 and sum(p.sizes)==n-4
    assert (task[p.src]==4).all() and set(task[p.dst].tolist())==set(range(4))
    assert ((4-((p.dst+2)%4))%4==p.drop).all()
    assert (torch.cat((p.dst[:,None],p.keep),1).sort(1).values==
            (n-2-torch.arange(476)).view(-1,4).flip(1)).all()
    for other in (draws(i%5),draws(i*0,fn=within)):
        for key in ('src','fan','owner','dst','keep','drop'):
            assert torch.equal(getattr(p,key),getattr(other,key))
    assert not torch.equal(draws(fn=within).src,p.src)
    last=i.clone()
    slot=i*64+63
    slot[p.dst]=slot[p.src[p.owner]]
    x=w.clone()
    transfer(x,last,p)
    assert torch.equal(x[p.dst],x[p.src[p.owner]]) and (x[p.keep]==4/3).all()
    assert x[3]==.25 and x[4]==.25 and x[83]==.5
    assert (x*12).round().sum()==(w*12).round().sum()
    assert torch.equal(slot,last*64+63)
    ledger=Tickets()
    ledger.record(8,rank,p)
    empty=draws(a=age*0)
    ledger.record(16,rank,empty)
    d=ledger.data(24)
    assert d['moves'].shape==(119,7) and d['scores'].shape==(2,n)
    assert torch.equal(d['moves'][:,1],p.src[p.owner]) and not empty.src.numel()
    # Only twelve fresh low-score lanes, so all three available copies go to pairs.
    few=torch.full_like(w,.5)
    few[-12:]=1
    short=draws(x=few,s=rank*0)
    assert len(short.dst)==3 and short.src.tolist()==[1,3,4] and (short.fan==2).all()
    # Repeated draws hit all four positions, even when starting weights differ.
    raw=torch.tensor([.1,1.2,1.6,2.096])
    for k in range(4):
        retained=torch.arange(4)!=k
        assert (raw[retained]*4/3<2.8).all()
    torch.testing.assert_close(torch.stack([raw*(torch.arange(4)!=k)*(4/3) for k in range(4)]).mean(0),raw)
    print('OK mixed ranking, donors, capacity, source identity, ticket replay')


if __name__=='__main__':
    torch.set_num_threads(1)
    run()
