"""Exact two-coin variance and cost against six real 32-step storage resets."""
import torch
from types import SimpleNamespace
import stream_scores as s
from stream_order import FULL,FIRST,Event
from cut_scores import CutScores,partitions


def run():
    torch.set_num_threads(2)
    s.DIM=3
    basis=torch.tensor([1.,3.,-2.])
    def vjp(actor,st,ids,c,*,full_backward=False):
        assert full_backward
        return c.sum(1)[:,None]*basis
    s.wide_paths=vjp
    mu=torch.tensor([[.125,-.25,.25],[.375,-.75,.5]],dtype=torch.double)
    a=torch.tensor([.5,2.,3.],dtype=torch.double)
    rule=CutScores(torch.arange(FULL),tuple(mu),a)
    rule.full_backward=True
    assert rule.breakdown()['residual'].shape==(0,3,2)
    spec=[(0,17,16,31),(8,12,24,25),(16,12,17,16),(24,8,56,113),
          (24,14,1,9),(24,24,8,8),(32,32,110,35),(40,8,123,127)]
    zeros=torch.zeros(192,FULL,dtype=torch.bool)
    age=torch.arange(32,224)[:,None].expand(-1,FULL)
    ratio=torch.tensor([1.25])
    adv=(torch.arange(192)[:,None]*3+torch.arange(FULL)[None,:]*5).remainder(7).float()-3.
    for j,(t,b,x,y) in enumerate(spec):
        zeros[t+x-1,900+j]=True
        zeros[t+y-1,4000+j]=True
    for j in range(0,192,32):
        for i,(t,b,x,y) in enumerate(spec):
            if t//32==j//32:
                p=Event(t+FIRST,torch.tensor([900+i]),torch.tensor([4000+i]),None,torch.tensor([b]),0,0,[])
                rule.admit(p,ratio)
        st=SimpleNamespace(dones=zeros[j:j+32,:,None])
        rule.segment(FIRST+j,None,st,adv[j:j+32],age[j:j+32],torch.zeros(32,FULL,dtype=torch.long),ratio)
    ref,d,full=rule.result()
    out=rule.breakdown()
    used,rest=out['spent'].long(),out['residual']
    assert len(ref['birth'])==0 and d.tolist()==[list(r[2:]) for r in spec]
    slot=torch.tensor([FIRST+r[0] for r in spec])
    assert torch.equal(partitions(slot,d)[0],used)
    def variance(coin):
        # The two possible retained paths have equal probability. Compute the variance
        # around their arithmetic mean directly, including the two distinct centers.
        x=coin-coin.mean(0)
        v=(x[:,0]*x[:,1]).mean(0)*ratio.double()[0].square()
        return torch.stack((v.sum(),(v*a.square()).sum()))
    for i,(t,b,x,y) in enumerate(spec):
        begin=max(t-b,(t//32)*32)
        def value(j,stop):
            z=(x,y)[j]
            lane=(900,4000)[j]+i
            return (basis.double()*adv[begin:t+min(stop,z),lane].sum()-mu*min(stop,z))
        both=torch.stack([value(j,350) for j in (0,1)])
        torch.testing.assert_close(full[i],variance(both))
        for k in range(3):
            h=32*(k+1)-t%32
            part=torch.stack([value(j,h) for j in (0,1)])
            # Even a designated lane that has already finished is never replaced.
            coin=part.mean(0)+both-part
            torch.testing.assert_close(coin.mean(0),both.mean(0))
            torch.testing.assert_close(rest[i,k],variance(coin))
            assert used[i,k].tolist()==[min(x,h),min(y,h)]
            assert (x+y+sum(used[i,k]).item())/2==(x+y)/2+used[i,k].double().mean()
            if max(x,y)<=h:
                assert not rest[i,k].any()
    print('offsets 8/16/24/32, first/second/third edge, asymmetric termination and both signed centers passed')


if __name__=='__main__':
    run()
