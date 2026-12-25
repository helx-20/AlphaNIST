"""Check the exact active period, recovery at a reset, independent controls and the full ordering."""
from types import SimpleNamespace
import sys
import torch
import numpy as np

from stream_order import FULL,REF,FIRST,CHECK,Event,END
from mirror_order import MirrorOrder,swap_bits,triple
from mirror_noise import MirrorNoise,couple,replay,snapshot
from capacity_order import CapacityOrder


def order_test():
    torch.manual_seed(4447)
    order=torch.randperm(FULL)
    for b in (21100,21199,21911):
        for rank in (0,1):
            term=b%3
            m=MirrorOrder(order,b,rank,8,source='new8')
            c=CapacityOrder(order,b,rank,8,source='new8')
            coins=swap_bits(b,rank)
            age=torch.zeros(FULL,dtype=torch.long)
            n=0
            for t in CHECK:
                age+=8
                age[(age>190)|(torch.rand(FULL)<.13)]=0
                z=torch.randn(FULL,2,dtype=torch.double)
                if term==2:
                    z.fill_(1.)
                elif term==0:
                    z.fill_(-1.)
                p=m.choose(t,age,z)
                q=c.choose(t,age,z)
                hit=q.membership[:,3]
                assert torch.equal(p.source[::2],q.source[hit])
                assert p.taken==[q.taken[3]]*3
                if t<FIRST:
                    assert p.destination.numel()==0
                else:
                    s=triple(p)
                    assert s.shape==(q.taken[3],3)
                    join=order[REF+2*n:REF+2*(n+len(s))].view(-1,2).clone()
                    flip=torch.as_tensor(coins[n:n+len(s)]).bool()
                    join[flip]=join[flip].flip(1)
                    assert torch.equal(s[:,1:],join)
                    n+=len(s)
            assert m.finish()==n and n<=256
            if term==0:
                assert n==0


class Actor:
    def __init__(self,dev):
        self.mu=torch.randn(FULL,8,device=dev)
        self.sd=torch.rand(8,device=dev)+.11
        self.actor=self

    def act(self,obs):
        self.dist=torch.distributions.Normal(self.mu,self.sd,validate_args=False)
        a=self.dist.sample().detach()
        self.native=a.clone()
        self.transition=SimpleNamespace(actions=a,distribution_params=(self.dist.mean,self.dist.stddev),
                                        actions_log_prob=self.get_output_log_prob(a))
        return a

    def get_output_log_prob(self,action):
        return self.dist.log_prob(action).sum(-1)


def trial(dev):
    torch.manual_seed(42341)
    g=Actor(dev)
    tracker=MirrorNoise(dev)
    tr=torch.tensor([[1,10,11],[2,12,13],[1,14,15]],device=dev)
    start=[0,0,8]
    lengths=torch.tensor([[3,7,2],[9,3,2],[2,2,1]],device=dev)
    for t in range(END-FIRST):
        if t in (0,8):
            ids=tr[:2] if t==0 else tr[2:]
            n=len(ids)
            pick=Event(FIRST+t,ids[:,0].repeat_interleave(2),ids[:,1:].flatten(),None,
                       torch.full((2*n,),8,device=dev),99,n,[])
            tracker.add(pick)
        initial=snapshot(dev)
        actual=tracker.act(g,None,FIRST+t)
        old=g.native.clone()
        sd=g.dist.stddev
        eps=replay(g.mu,sd,old,initial,snapshot(dev))
        done=torch.zeros(FULL,dtype=torch.bool,device=dev)
        unsafe=done.clone()
        for i,(s,b,c) in enumerate(tr):
            dt=t-start[i]
            if 0<=dt<int(lengths[i,:2].min()):
                old[b]=g.mu[b]-sd[b]*eps[s]
            for j,k in enumerate((s,b,c)):
                if dt+1==int(lengths[i,j]):
                    done[k]=True
                    unsafe[k]=j==1
        assert torch.equal(old,actual)
        assert torch.equal(g.transition.actions_log_prob,g.get_output_log_prob(actual))
        tracker.done(done,done&~unsafe,unsafe)
    out=tracker.finish(lengths.cpu())
    assert out['paired'].tolist()==[3,3,2]
    assert out['outcomes'].tolist()==[[0,1,0]]*3
    assert out['moments'][0].tolist()==[5]*8


if __name__=='__main__':
    torch.set_num_threads(2)
    order_test()
    trial(torch.device('cuda' if 'gpu' in sys.argv else 'cpu'))
    print('MIRROR_NOISE_OK')
