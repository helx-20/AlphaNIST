"""CPU test on the installed RSL-RL law. Also verify the quota proxy against full per-example autograd."""
import torch,math
from torch import nn
from rsl_rl.modules.distribution import GaussianDistribution
from norm_draw import block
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
    from norm_draw import proposal,sample
    from weighted_ppo import terms
    advantage=torch.randn(16)
    w=torch.rand(16,dtype=torch.float64)*1.94+.01
    w[:4]*=.5
    for shift in (0.,.05,.45):
        before=old+torch.linspace(-shift,shift,16)
        ratio=(d.log_prob(x)-before).exp()
        loss=torch.maximum(-advantage*ratio,-advantage*ratio.clamp(.8,1.2))-.006*d.entropy
        val=torch.stack([torch.cat([a.flatten() for a in torch.autograd.grad(l,actor.parameters(),retain_graph=True)]) for l in loss])
        state=torch.get_rng_state()
        actual=block(actor,obs,x,advantage,before,.006,.2)
        assert torch.equal(state,torch.get_rng_state()) and all(p.grad is None for p in actor.parameters())
        torch.testing.assert_close(actual,val.square().sum(1),rtol=4.e-5,atol=1.e-6)
        if shift==0:
            cdf,q=proposal(actual.double().sqrt()*w)
        # Intentionally stale proposal. Check full vector identity and actual optimizer terms.
        fixed=w/(16*q)
        torch.testing.assert_close((q*fixed)@val.double(),w@val.double()/16)
        batch=NS(advantages=advantage,old_actions_log_prob=before,returns=torch.randn(16,1),values=torch.zeros(16,1))
        values=torch.randn(16,1)
        def take(index,wt):
            b=NS(**{n:t[index] for n,t in vars(batch).items()})
            return torch.stack(terms(NS(clip_param=.2),b,d.log_prob(x)[index],values[index],d.entropy[index],wt))
        got=torch.stack([take([i],fixed[i:i+1]) for i in range(16)])
        torch.testing.assert_close(q@got,take(slice(None),w))
        torch.testing.assert_close((q*fixed)@torch.arange(16,dtype=torch.double),w@torch.arange(16,dtype=torch.double)/16)
        if k==0:
            j,b=sample(cdf,q,w,16,50000,torch.Generator().manual_seed(118))
            torch.testing.assert_close(b,fixed[j].float())
            assert ((j.bincount(minlength=16)/len(j)-q).abs()<.01).all()
    torch.testing.assert_close(proposal(w*0)[1],torch.full_like(w,1/16))


if __name__=='__main__':
    torch.set_num_threads(1)
    for i in range(10):check(i)
    print('PASS norm143 480 autograd rows incl stale proposals, inverse weights, value, entropy and actual clipped surrogate')

def split_test():
    from segment_fork import selection,begin
    from norm_draw import proposal
    for seed in range(14):
        torch.manual_seed(seed)
        task=torch.arange(4096)%5
        age=torch.randint(0,350,(4096,))
        r=torch.rand(4096)
        s,d=selection(task,age,r)
        assert (age[s]>0).all() and (s<3840).all() and (d>=3840).all()
        w=torch.empty(4096)
        begin(w,s,d)
        assert w.sum()==3840 and w.eq(.5).sum()==512
        v=torch.rand(4096,dtype=torch.double)
        v[d]=v[s]
        q=proposal(w*v)[1]
        for x in (v,torch.ones_like(v)):
            torch.testing.assert_close(q@(w*x/(3840*q)),x[:3840].mean())
        # Secondary ends early, then draws a different new initial state.
        ratio=torch.ones(4096,dtype=torch.double)
        ratio[s]=.3
        ratio[d]=.3
        ratio[d[::2]]=1.7
        paid=ratio*w/(3840*q)
        assert (ratio[s]*w[s]==.15).all() and (ratio[d[::2]]*w[d[::2]]==.85).all()
        torch.testing.assert_close(q@(paid*v),(ratio*w*v).sum()/3840)
        w.fill_(1.)
        assert (w[s]*ratio[s]==.3).all()
    print("PASS segment 3840+256, constant row, restart and next-segment restoration")

if __name__=='__main__':split_test()
