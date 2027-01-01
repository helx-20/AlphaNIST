"""Exact enumeration for quartet weights and a per-parameter gradient cross-check."""
import torch
from torch import nn
from clean_four import block,draw,probabilities,accounting
from clean_law import law,ratio


def masks():
    for drop in (0,1,2,5,10,99):
        t=torch.arange(100)%5
        x=torch.linspace(0,1,100,dtype=torch.float64)
        bad=torch.zeros_like(t,dtype=torch.bool)
        bad[[drop,98,99]]=True
        for k in ('base','rows','risk','both','root','turn'):
            p,q,c=law(t,x,bad,k)
            r=ratio(p,q)
            assert r.isfinite().all() and r[bad].sum()==0 and r.max()<=2
            torch.testing.assert_close(q*r,p)
            y=torch.randn(100,dtype=torch.float64)
            torch.testing.assert_close((q*r)@y,p@y)
            u=torch.cat((torch.zeros(1),c[c<1],torch.rand(32000,dtype=torch.float64)))
            assert not bad[torch.searchsorted(c,u,right=True)].any()


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.l=nn.Sequential(nn.Linear(6,7),nn.LayerNorm(7),nn.SiLU(),nn.Linear(7,3))
        self.distribution=nn.Module()
        self.distribution.std_param=nn.Parameter(torch.tensor([.03,.6,1.3]))
        self.distribution.std_range=(.05,1.)
    def forward(self,x):return self.l(x)


def derivative():
    net=Tiny().double()
    x=torch.randn((16,6),dtype=torch.float64)
    adv=torch.randn(16,dtype=x.dtype)
    mu=net(x).detach()
    sd=net.distribution.std_param.detach().clamp(.05,1.).expand_as(mu)
    a=mu+sd*torch.randn_like(mu)
    z=block(net,x,a,adv,mu,sd,.006)
    normal=torch.distributions.Normal(net(x),net.distribution.std_param.clamp(.05,1.))
    lp=normal.log_prob(a).sum(1)
    loss=-adv*(lp-lp.detach()).exp()-.006*normal.entropy().sum(1)
    def derivative(i):
        return torch.cat([g.flatten() for g in torch.autograd.grad(loss[i],tuple(net.parameters()),retain_graph=True)])
    g=torch.stack([derivative(i) for i in range(16)]).reshape(4,4,-1)
    torch.testing.assert_close(z,g@g.transpose(1,2),rtol=1e-10,atol=1e-8)
    assert all(p.grad is None for p in net.parameters())


def sample():
    z=torch.randn((800,4,8),dtype=torch.float64)
    z[:80,:2]=0
    z[:40]=0
    z[100:300,0]*=300
    v=z.norm(dim=2)
    q=z@z.transpose(1,2)
    p=probabilities(v)
    assert (p>=.05).all()
    torch.testing.assert_close(p[:40],torch.full_like(p[:40],.25))
    # Integrate every shift exactly over its intervals and all rotations.
    edges=torch.cat((p[:,:3].cumsum(1).mul(4).remainder(1),torch.zeros_like(p[:,:1]),torch.ones_like(p[:,:1])),1).sort(1).values
    prob=torch.zeros(800,4,4,dtype=z.dtype)
    for left,right in zip(edges.T[:-1],edges.T[1:],strict=True):
        for k in range(4):
            x=((left[:,None]+right[:,None])/2+(torch.arange(4)+k)%4)/4
            col=torch.searchsorted(p.cumsum(1),x,right=True).clamp_max(3)
            prob.scatter_add_(2,col.unsqueeze(2),((right-left)[:,None,None]/4).expand(-1,4,1))
    torch.testing.assert_close(prob,p[:,None,:].expand_as(prob))
    torch.testing.assert_close(prob@(z/(4*p[:,:,None])),z.mean(1,keepdim=True).expand_as(z))
    hit=draw(p,torch.Generator().manual_seed(15))
    a=accounting(q,p,hit)
    assert a[0]>a[1]>=0 and a[2]>=0
    assert draw(p[:40],torch.Generator()).sort(1).values.eq(torch.arange(4)).all()
    torch.testing.assert_close((z.square().sum(2)/p).sum(1)-(z.sum(1)**2).sum(1),
                               ((z/p[:,:,None]-z.sum(1,keepdim=True)).square().sum(2)*p).sum(1))


if __name__=='__main__':
    torch.manual_seed(130151)
    torch.set_num_threads(2)
    masks()
    derivative()
    sample()
    print('6 masks x 6 laws, 16 per-row actor gradients, 800 exact quartet integrations OK')
