"""Preserve native policy draws except for B while its first episode and A's are both alive."""
import torch
from stream_order import FIRST,END,FULL
from mirror_order import triple


def replay(mu,sd,action,state,after):
    assert mu.shape==action.shape and mu.dtype==action.dtype==sd.dtype==torch.float32
    assert sd.shape==mu.shape and state.dtype==torch.uint8 and after.shape==state.shape
    gen=torch.Generator(device=mu.device)
    native=torch.normal(mu,sd,generator=gen.set_state(state))
    assert torch.equal(gen.get_state(),after)
    eps=torch.normal(torch.zeros_like(mu),torch.ones_like(sd),generator=gen.set_state(state))
    assert torch.equal(gen.get_state(),after)
    torch._assert_async(torch.eq(native,action).all(),'native draw missing or reordered')
    torch._assert_async((sd>0).all()&torch.isfinite(action).all(),'nonfinite draw')
    torch._assert_async(torch.eq(mu+sd*eps,native).all(),'normal kernel differs from affine draw')
    return eps


def couple(mu,sd,eps,action,ids,live):
    """Every B participates once at most. An A can later be the source for a new episode."""
    a,b,c=ids.T
    assert live.dtype==torch.bool and live.shape==ids.shape
    both=live[:,0]&live[:,1]
    action[b]=torch.where(both[:,None],mu[b]-sd[b]*eps[a],action[b])
    expected=eps.clone()
    expected[b]=torch.where(both[:,None],-eps[a],eps[b])
    torch._assert_async(torch.eq(action,mu+sd*expected).all(),'unintended action change')
    z=expected[ids]
    torch._assert_async(((z[:,0]==-z[:,1])|~both[:,None]).all(),'missing mirror')
    return z,both


def snapshot(device):
    return torch.cuda.get_rng_state(device) if device.type=='cuda' else torch.get_rng_state()


class MirrorNoise:
    def __init__(self,device):
        self.ids=torch.empty(0,3,device=device,dtype=torch.long)
        self.live=self.ids.bool()
        self.count=self.ids.clone()
        self.outcome=self.ids.clone()
        self.paired=self.ids[:,0].clone()
        self.moments=torch.zeros(16,8,device=device,dtype=torch.double)
        self.states=[]
        self.prev=[]
        self.diff=self.moments.new_zeros(())

    def add(self,p):
        ids=triple(p)
        assert ids.unique().numel()==ids.numel()
        self.ids=torch.cat((self.ids,ids))
        self.live=torch.cat((self.live,torch.ones_like(ids,dtype=torch.bool)))
        self.count=torch.cat((self.count,torch.zeros_like(ids)))
        self.outcome=torch.cat((self.outcome,torch.full_like(ids,-1)))
        self.paired=torch.cat((self.paired,torch.zeros_like(ids[:,0])))
        assert len(self.ids[:,1:].unique())==2*len(self.ids)

    def act(self,alg,obs,k):
        assert k==FIRST+len(self.states)
        device=self.ids.device
        state=snapshot(device)
        action=alg.act(obs)
        after=snapshot(device)
        self.states.append(torch.stack((state,after)))
        tx=alg.transition
        mu,sd=tx.distribution_params
        assert mu.shape==(FULL,8) and tx.actions.data_ptr()==action.data_ptr()
        eps=replay(mu,sd,action,state,after)
        z,both=couple(mu,sd,eps,action,self.ids,self.live)
        tx.actions_log_prob=alg.actor.get_output_log_prob(action).detach()
        expected=torch.distributions.Normal(mu,sd,validate_args=False).log_prob(action).sum(-1)
        logp=tx.actions_log_prob.reshape(-1)
        assert logp.shape==expected.shape
        self.diff=torch.maximum(self.diff,(logp-expected).abs().max().double())
        assert torch.equal(snapshot(device),after)
        # The joint moments use only triples alive at the start of the step.
        mask=self.live.all(1)[:,None].double()
        u,v,w=z.double().unbind(1)
        for i,y in enumerate([torch.ones_like(u),u,v,w,u*u,v*v,w*w,u*v,u*w,v*w]):
            self.moments[i]+=(mask*y).sum(0)
        for i,h in enumerate((u,v,w)):
            self.moments[10+2*i]+=(self.live[:,i,None]*h).sum(0)
            self.moments[11+2*i]+=(self.live[:,i,None]*h.square()).sum(0)
        # Include the terminal step in both lengths.
        self.count+=self.live
        self.paired+=both
        return action

    def done(self,ended,success,unsafe):
        assert ended.shape==success.shape==unsafe.shape==(FULL,)
        hit=self.live&ended[self.ids]
        reason=torch.where(unsafe,1,torch.where(success,0,2))
        self.outcome=torch.where(hit,reason[self.ids],self.outcome)
        self.live&=~hit

    def finish(self,steps):
        assert not self.live.any() and (self.outcome>=0).all()
        assert len(self.states)==END-FIRST and len(self.count)==len(steps)
        assert torch.equal(self.count.cpu(),steps)
        joint=int(self.count.min(1).values.sum())
        assert (self.moments[0]==joint).all()
        assert torch.equal(self.moments[4],self.moments[5])
        assert torch.equal(self.moments[4],-self.moments[7])
        assert torch.equal(self.paired,self.count[:,:2].min(1).values)
        assert self.diff==0 and torch.isfinite(self.moments).all()
        return dict(states=torch.stack(self.states),moments=self.moments.cpu(),log_prob=float(self.diff),
                    outcomes=self.outcome.cpu(),paired=self.paired.cpu(),lanes=self.ids.cpu())
