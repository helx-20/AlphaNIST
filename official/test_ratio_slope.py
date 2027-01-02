import torch
from torch import nn
from torch.distributions import Normal
from ratio_slope import Counter
from norm_draw import block

torch.manual_seed(1440420)
torch.set_num_threads(1)


class Agent(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(16,32),nn.LayerNorm(32),nn.SiLU(),nn.Linear(32,8))
        self.distribution=nn.Module()
        self.distribution.std_range=(.001,3.)
        self.distribution.std_param=nn.Parameter(torch.ones(8)*.1)
    def forward(self,x):
        return self.net(x)


def by_grad(x,a,mu0,s0,mu,s,w,clip):
    def p(m,t,c=False):
        u=t.log().detach().requires_grad_()
        den=Normal(mu0,s0).log_prob(x).sum(1)
        r=(Normal(m,u.exp()).log_prob(x).sum(1)-den).exp()
        objective=a*r
        if c: objective=torch.minimum(objective,a*r.clamp(1.-clip,1.+clip))
        return torch.autograd.grad(-(objective*w).mean(),u)[0][3]
    return torch.stack((p(mu0,s0),p(mu,s0),p(mu0,s),p(mu,s),p(mu,s,True)))


q=Agent()
cl=.2
n=384
seen=torch.zeros(2)
for k in range(12):
    x=torch.randn(n,16)
    m=q(x).detach()
    s=q.distribution.std_param.detach()*.4
    p=m+torch.randn_like(m)*(.0012*k)
    t=s*(1.+.13*torch.randn_like(s))
    y=Normal(p,t).sample()
    old=Normal(p,t).log_prob(y).sum(-1)
    adv=torch.randn(n)
    adv[::9]=0.
    w=torch.rand(n).double()*1.4+.13
    r=Counter([p,t.expand_as(p)],w)
    saved=torch.get_rng_state()
    for j in range(20):
        i=(j%3)
        with torch.no_grad():q.distribution.std_param[3]=.1+j*.0003
        for l in range(0,n,128):
            g=slice(l,l+128)
            args=(q,x[g],y[g],adv[g],old[g],(.0,.0024,.006)[i],cl)
            a=block(*args)
            b=block(*args,monitor=r)
            assert torch.equal(a,b)
        r.close()
        lo=q.distribution.std_param.detach()*.4
        h=by_grad(*[v.double() for v in (y,adv,p,t,m,lo,w)],cl)
        table=r.results[-1]
        seen+=table[7:9].float()
        torch.testing.assert_close(h[:4],table[:4],atol=3.e-5,rtol=2.e-5)
        # Use the exact scorer precision on the discontinuous clipping branch.
        sd=lo.clone().requires_grad_()
        prob=(Normal(m,sd).log_prob(y).sum(1)-old).exp()
        loss=-torch.minimum(adv*prob,adv*prob.clamp(1.-cl,1.+cl))
        active=(torch.autograd.grad((loss*w).mean(),sd)[0]*lo)[3]
        torch.testing.assert_close(active.double(),table[6],atol=5.e-6,rtol=2.e-5)
        assert abs(h[4]-table[6])<=table[11]+1.e-9
        if k==6 and j==17 and table[10]>0:
            print('MASK_FLIP_ACCOUNTED',table[10:].tolist())
    assert torch.equal(saved,torch.get_rng_state())
    c=r.dump()
    assert len(c['table'])==20 and len(c['err'])==5
assert (seen>0).all()
assert all(v.grad is None for v in q.parameters())
print('SLOPE_PASSED',240,seen.tolist())
