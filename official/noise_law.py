"""Fixed multiplier on the policy law, leaving raw learnable scale and Adam state intact."""
import math
from types import MethodType
import torch
from torch.distributions import Normal

FACTOR = 0.4


def apply(dist):
    # All calls, during both collection and learning, use this same Normal.
    assert type(dist).__name__=='GaussianDistribution' and dist.std_type=='scalar'
    assert dist.std_param.shape==(8,) and dist.std_param.requires_grad
    assert 'update' not in dist.__dict__
    def update(self, mlp_output):
        base=self.std_param.clamp(*self.std_range)
        self._distribution=Normal(mlp_output,base*FACTOR)
    dist.update=MethodType(update,dist)


def direct(x,mu,s):
    # Independent float64 reference, per action.
    z=(x.double()-mu.double())/s.double()
    return (-0.5*z.square()-s.double().log()-0.5*math.log(2*math.pi)).sum(-1)


def compare(x,mu,s,old,raw,lo,hi):
    expect=raw.detach().clamp(lo,hi).mul(0.4).expand_as(x)
    assert s.shape==expect.shape and torch.equal(s,expect) and (s>0).all()
    ref=direct(x,mu,expect)
    assert old.numel()==ref.numel()
    logerr=(old.reshape_as(ref).double()-ref).abs().max()
    assert torch.isfinite(logerr) and logerr<5.e-5
    return float(logerr.detach())


def install(alg,seed):
    actor=alg.actor
    dist=actor.distribution
    apply(dist)
    original=alg.act
    count=0
    def act(obs):
        nonlocal count
        if count>=32: return original(obs)
        d=dist.std_param.device
        pre=torch.cuda.get_rng_state(d)
        x=original(obs)
        post=torch.cuda.get_rng_state(d)
        tr=alg.transition
        mu,s=tr.distribution_params
        assert torch.equal(x,tr.actions) and x.shape==(4096,8)
        p=dist.std_param.detach()
        base=p.clamp(*dist.std_range)
        sd=base*0.4
        old=tr.actions_log_prob
        err=compare(x,mu,s,old,p,*dist.std_range)
        # Reproduce the draw on a private generator without moving the training stream.
        g=torch.Generator(device=d)
        g.set_state(pre)
        check=torch.normal(mu,sd.expand_as(mu),generator=g)
        assert torch.equal(g.get_state(),post) and torch.equal(check,x)
        g.set_state(pre)
        eps=torch.normal(torch.zeros_like(mu),torch.ones_like(mu),generator=g)
        assert torch.equal(g.get_state(),post)
        recon=(mu+eps*sd-x).abs().max()
        assert float(recon)<1.e-5
        fresh=actor(obs)
        assert torch.equal(fresh,mu)
        lr=Normal(fresh,sd).log_prob(x).sum(-1)-old.flatten()
        ratio=(lr.exp()-1.).abs().max()
        assert float(ratio)<1.e-5 and torch.equal(post,torch.cuda.get_rng_state(d))
        print('ACTUAL_NOISE',seed,count,FACTOR,float(base[3]),float(sd[3]),err,float(ratio),float(recon),
              float(eps.mean()),float(eps.square().mean()),flush=True)
        count+=1
        return x
    alg.act=act
