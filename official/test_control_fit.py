"""Likelihood controls: direct score probes, stopped features and closed-form optimum."""
import numpy as np
import torch
from torch import nn
from control_fit import equations,design,fit,WIDTH,PENALTY
from control_rows import layout,contributions


class Net(nn.Module):
    activation_checkpointing=False
    def __init__(self):
        super().__init__()
        self.distribution=nn.Module()
        self.distribution.std_param=nn.Parameter(torch.linspace(.4,.8,8))
        self.layers=nn.Sequential(nn.Linear(7,12),nn.LayerNorm(12),nn.ELU(),nn.Linear(12,8,bias=False))

    def forward(self,obs):
        return self.layers(obs['policy'][...,:7])


def test():
    torch.manual_seed(1139)
    actor=Net()
    n=21
    pars,_,p=layout(actor)
    obs=dict(policy=torch.randn(n,150),perception=torch.randn(n,2304))
    net={'mu':torch.zeros(294),'sd':torch.ones(294)}
    for j,i,k in [(0,294,256),(2,256,256),(4,256,3)]:
        net[f'layers.{j}.weight']=torch.randn(k,i)*.02
        net[f'layers.{j}.bias']=torch.randn(k)*.04
    mu=actor(obs)
    mean=mu.detach()
    std=actor.distribution.std_param
    sigma=std.detach().expand_as(mean)
    action=mean+sigma*torch.randn_like(mean)
    age=torch.arange(n)*16
    step=torch.arange(n)%7
    f=design(net,obs,torch.randn(n,requires_grad=True),age,step,mu)
    assert f.shape==(n,WIDTH) and not f.requires_grad
    assert torch.equal(f[:,0],torch.ones_like(f[:,0]))
    assert torch.equal(f[:,-8:],mean.double())
    assert torch.equal(f[:,-15],age.double()/350.)
    assert torch.equal(f[:,-10],(32-step).double()/32.)
    adv=torch.randn(n)
    w=torch.rand(n)+.3
    b=(f@torch.randn(WIDTH,dtype=torch.double)*.01).float()
    ll=-torch.distributions.Normal(mu,std).log_prob(action).sum(-1)
    def grad(loss):
        return torch.cat([q.flatten() for q in torch.autograd.grad(loss,pars,retain_graph=True)]).detach().double()
    mat=torch.stack([grad(t) for t in ll])
    torch.testing.assert_close(grad((ll*w*(adv-b)).sum()),(mat*(w*(adv-b))[:,None]).sum(0),atol=1.e-5,rtol=1.e-5)
    Y=(mat*adv[:,None]).reshape(3,7,p).sum(1)
    X=(Y-7*torch.randn(p)*.002).float()
    before=torch.get_float32_matmul_precision()
    q,r,check=contributions(actor,obs,action,mean,sigma,X,range(n))
    assert len(check)==n and torch.get_float32_matmul_precision()==before
    torch.testing.assert_close(q,mat.square().sum(1),atol=1.e-6,rtol=2.e-6)
    torch.testing.assert_close(r,(mat*X.repeat_interleave(7,0)).sum(1),rtol=1.e-5,atol=5.e-5)
    torch.testing.assert_close((r*adv).reshape(3,7).sum(1),(Y*X).sum(1),rtol=5.e-6,atol=5.e-5)
    q2,r2,_=contributions(actor,obs,action,mean,sigma)
    torch.testing.assert_close(q,q2)
    assert not r2.any()
    try:
        contributions(actor,obs,action.detach().clone().requires_grad_(),mean,sigma)
    except AssertionError:
        pass
    else:
        raise AssertionError('did not reject a connected action')



def regression():
    rng=np.random.default_rng(71)
    n=330
    v=rng.normal(size=(n,6))
    x=np.c_[np.ones(n),v,2.*np.ones(n)]
    a=rng.normal(size=n)
    w=rng.uniform(.3,2.,n)
    q=rng.uniform(.5,4.,n)
    r=q*(x[:,2]*.3+.21)+rng.normal(size=n)
    data=equations(*[torch.tensor(c) for c in (x,w,q,r,a)])
    z=fit(**data)
    assert z['used']==7 and z['beta'][-1]==0.
    d=w**2*q
    y=r/q
    test=x@z['beta']
    np.testing.assert_allclose(z['weighted'],np.average(a,weights=w))
    np.testing.assert_allclose(z['constant'],np.average(y,weights=d))
    assert z['loss']<z['constant_loss']
    m=np.average(v,weights=d,axis=0)
    sd=np.sqrt(np.average((v-m)**2,weights=d,axis=0))
    mat=np.c_[np.ones(n),(v-m)/sd]
    root=np.sqrt(d/d.sum())
    zz=np.r_[root[:,None]*mat,np.c_[np.zeros(6),np.eye(6)*np.sqrt(PENALTY)]]
    b=np.linalg.lstsq(zz,np.r_[root*y,np.zeros(6)],rcond=None)[0]
    np.testing.assert_allclose(mat@b,test,atol=1.e-12)
    constant=x[:,[0,7]]
    inp=equations(*[torch.tensor(c) for c in (constant,w,q,r,a)])
    ctl=fit(**inp)
    assert ctl['used']==1
    np.testing.assert_allclose(ctl['beta'],[z['constant'],0.])


if __name__=='__main__':
    torch.set_num_threads(2)
    test()
    regression()
    print('Detached scores, layer projections, signed weights and independent ridge solve verified.')
