"""CPU test on the installed RSL-RL law. Also verify the quota proxy against full per-example autograd."""
import torch,math
from torch import nn
from rsl_rl.modules.distribution import GaussianDistribution
from clean_four import block
from noise_law import apply,compare
from types import SimpleNamespace as NS
from pool_schedule import coefficient

class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc=nn.Sequential(nn.Linear(6,32),nn.LayerNorm(32),nn.Tanh(),nn.Linear(32,8))
        self.distribution=GaussianDistribution(8,init_std=.1,std_range=(.02,1.))
    def forward(self,obs):
        return self.fc(obs)


def fails(f):
    try:f()
    except (AssertionError,RuntimeError):return
    raise ValueError('wrong probability model accepted')


def check(k):
    torch.manual_seed(k)
    actor=Actor()
    d=actor.distribution
    with torch.no_grad():d.std_param.copy_(torch.tensor([.01,.02,.03,.05482,.4,.99,1.,1.05]))
    original={n:v.clone() for n,v in actor.state_dict().items()}
    apply(d)
    fails(lambda:apply(d))
    assert set(original)==set(actor.state_dict()) and all(torch.equal(original[n],v) for n,v in actor.state_dict().items())
    obs=torch.randn(16,6)
    mu=actor(obs)
    d.update(mu)
    x=d.sample().detach()
    alt=d.std_param.detach().clamp(*d.std_range).expand_as(x)
    old=d.log_prob(x).detach()
    compare(x,mu,d.std,old,d.std_param,*d.std_range)
    def bad(s,prob):
        return lambda:compare(x,mu,s,prob,d.std_param,*d.std_range)
    for scale in (1.,.16,.6):
        s=scale*alt
        fails(bad(s,torch.distributions.Normal(mu,s).log_prob(x).sum(-1)))
    fails(bad(.4*alt,old+.0005))
    advantage=torch.randn(16)
    loss=-advantage*d.log_prob(x)-.006*d.entropy
    assert torch.allclose((d.log_prob(x)-old).exp(),torch.ones_like(old))
    val=torch.stack([torch.cat([a.flatten() for a in torch.autograd.grad(l,actor.parameters(),retain_graph=True)]) for l in loss])
    actual=block(actor,obs,x,advantage,mu.detach(),d.std.detach(),.006)
    ref=val.double().reshape(4,4,-1)
    torch.testing.assert_close(actual,ref@ref.mT,rtol=3.e-5,atol=.05)
    try:
        from strata_order import signals
    except ModuleNotFoundError:return
    st=NS(actions=x[None],distribution_params=(mu[None],d.std[None]),advantages=advantage[None])
    scale,mean=signals(st,d,.006)
    ref_p=torch.stack([torch.autograd.grad(l,d.std_param,retain_graph=True)[0][3] for l in loss])
    ref_m=torch.autograd.grad(loss.sum(),mu)[0][:,3]
    torch.testing.assert_close(scale,ref_p,rtol=2.e-5,atol=1.e-4)
    torch.testing.assert_close(mean,ref_m,rtol=2.e-5,atol=1.e-4)


if __name__=='__main__':
    import sys
    for k in range(7):check(k)
    assert coefficient(8,8)==coefficient(int(sys.argv[1]),int(sys.argv[1]))==.006
    print('GAUSSIAN_OK',sys.argv[1])
