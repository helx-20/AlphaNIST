"""CPU identity tests with synthesized policy gradients and full enumeration of small schedules."""
from itertools import permutations,product
from types import SimpleNamespace as NS
import numpy as np
import torch
from torch import nn
from strata_dispersion import calculate
from strata_order import keys,sorted_order,signals
from global_quota import profiles,CYCLE
from strata_actor import scaled_score,measure as proposed
from clean_four import measure


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.std=nn.Parameter(torch.linspace(.1,.4,8))
        self.distribution=NS(std_param=self.std,std_range=(.12,.39))
        self.net=nn.Sequential(nn.Linear(5,9),nn.LayerNorm(9),nn.Tanh(),nn.Linear(9,8))
    def forward(self,x):return self.net(x)


def check_actor():
    torch.manual_seed(943500)
    actor=Toy().double()
    N=1024
    dev=torch.device('cpu')
    beta=.006
    with torch.inference_mode():
        obs=torch.randn((32,32,5),dtype=torch.float64)
        mu=actor(obs)
        std=actor.std.clamp(*actor.distribution.std_range).expand_as(mu).clone()
        act=mu+torch.randn_like(mu)*std
        adv=torch.randn(32,32,dtype=torch.float64)
        st=NS(observations=obs,distribution_params=(mu,std),actions=act,advantages=adv)
        fail=adv.flatten()<-1.5
        w=torch.ones(N,dtype=torch.float64)
        q=measure(actor,st,torch.arange(N).view(-1,4),w,beta)
        v=q.diagonal(dim1=1,dim2=2).flatten()
        g=scaled_score(adv,act.view(-1,8),mu.view(-1,8),std.view(-1,8),actor.std,actor.distribution.std_range,beta)
        assert g[:,[0,7]].count_nonzero()==0
    rows=[]
    for i in range(N):
        z=torch.distributions.Normal(actor(obs.view(-1,5)[i].clone()),actor.std.clamp(*actor.distribution.std_range))
        loss=-adv.flatten()[i].clone()*z.log_prob(act.view(-1,8)[i].clone()).sum()-beta*z.entropy().sum()
        rows.append(torch.cat([p.reshape(-1) for p in torch.autograd.grad(loss,actor.parameters())]).detach())
    x=torch.stack(rows)
    torch.testing.assert_close(x[:,:8],g)
    torch.testing.assert_close(x.square().sum(1),v)
    for d in (4,8,16):
        p=torch.randperm(N)
        with torch.inference_mode():
            count,result=proposed(st,actor,w,v,p,beta,fail,d)
            scale,mean=signals(st,actor.distribution,beta)
            b,_,tail,mask,_=keys(count,p)
            blocks=[]
            for a,c in ((scale,None),(scale,mean),(mean,None)):
                i=sorted_order(count,p,a,c)[~tail].reshape(-1,20)
                y=x[i]
                u=(y-y.mean(1,keepdim=True)).square().sum((1,2))
                blocks.append(np.bincount(count[i[:,0]],weights=u,minlength=21)[1:])
            part=[]
            for key in (~mask,mask):
                groups=[x[(count==j)&key] for j in range(1,21)]
                energy=np.array([float(z.square().sum()) for z in groups])
                totals=torch.stack([z.sum(0) for z in groups])
                part.append((energy,(totals@totals.T).numpy()))
            E,G=map(np.stack,zip(*part))
            test,_=calculate(result['counts'],profiles(dev).numpy(),CYCLE,
                             E[:,None],G[:,None],np.array(blocks)[:,None])
            np.testing.assert_allclose(test[:,:,0],np.array(result['variance'])[:,:,0],rtol=1.e-10,atol=5.e-13)
            assert np.max(np.array(result['error']))<1.e-10


if __name__=='__main__':
    torch.set_num_threads(1)
    check_actor()
    print('Autograd and analytic dispersions agree across three pool sizes, four orders, five profiles')
