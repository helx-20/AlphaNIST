"""CPU identity tests with synthesized policy gradients and full enumeration of small schedules."""
from itertools import permutations,product
from types import SimpleNamespace as NS
import numpy as np
import torch
from torch import nn
from piece_exact import columns,exact,report
from piece_actor import scaled_score,scores,frequency,grams,CHOICES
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
    N=256
    dev=torch.device('cpu')
    beta=.006
    with torch.inference_mode():
        obs=torch.randn((32,8,5),dtype=torch.float64)
        mu=actor(obs)
        std=actor.std.clamp(*actor.distribution.std_range).expand_as(mu).clone()
        act=mu+torch.randn_like(mu)*std
        adv=torch.randn(32,8,dtype=torch.float64)
        st=NS(observations=obs,distribution_params=(mu,std),actions=act,advantages=adv)
        fail=adv.flatten()<-1.5
        w=torch.ones(N,dtype=torch.float64)
        q=measure(actor,st,torch.arange(N).view(-1,4),w,beta)
        v=q.diagonal(dim1=1,dim2=2).flatten()
        g=scaled_score(adv,act.view(-1,8),mu.view(-1,8),std.view(-1,8),actor.std,actor.distribution.std_range,beta)
        table=scores(v,adv.flatten(),fail,g,8)
        assert g[:,[0,7]].count_nonzero()==0
    rows=[]
    for i in range(N):
        z=torch.distributions.Normal(actor(obs.view(-1,5)[i].clone()),actor.std.clamp(*actor.distribution.std_range))
        loss=-adv.flatten()[i].clone()*z.log_prob(act.view(-1,8)[i].clone()).sum()-beta*z.entropy().sum()
        rows.append(torch.cat([p.reshape(-1) for p in torch.autograd.grad(loss,actor.parameters())]).detach())
    x=torch.stack(rows)
    torch.testing.assert_close(x[:,:8],g)
    torch.testing.assert_close(x.square().sum(1),v)
    for d in (4,8):
        for name in CHOICES:
            with torch.inference_mode():
                c=frequency(table,name,d,N)
                if name.endswith('32'):
                    assert (c.reshape(32,8)==c[:8]).all()
                gram=grams(actor,st,c,g,chunk=11)
                one=report(c.numpy(),v.numpy(),g.numpy(),fail.numpy(),adv.numpy().flatten(),gram,d)
            target=columns(c.numpy(),[v.numpy()],[x.numpy()],d)
            np.testing.assert_allclose(gram,target[2][0],rtol=1.e-10,atol=1.e-9)
            ref=exact(*target,d)
            for k in ref:
                np.testing.assert_allclose(one[k][0],ref[k][0],rtol=1.e-10,atol=1.e-9)
    assert all(p.grad is None for p in actor.parameters())


def check_formula():
    r=np.random.default_rng(237)
    for c,k,d in [([1,2,3,2],4,2),([1,1,4,2],4,2),([1,2,1,1],5,4),([3,1,2,1,1,4],4,2),([2,2,2,2],4,2)]:
        c=np.array(c)
        options=[list(permutations(np.where(c==j)[0])) for j in np.unique(c)]
        for _ in range(7):
            x=r.normal(size=(len(c),7))+r.normal(size=7)
            sample=[]
            for order in product(*options):
                ids=np.concatenate(order)
                seq=np.repeat(ids,c[ids])
                for t in range(k):
                    z=seq[t::k]
                    assert len(z)==len(set(z))==len(c)//d
                    sample.append((x[z]*(k/c[z,None])).sum(0)/len(c))
            m=exact(*columns(c,[(x*x).sum(1)],[x],d,k),d)
            np.testing.assert_allclose(np.mean(sample,0),x.mean(0),atol=1.e-12)
            np.testing.assert_allclose(np.var(sample,0).sum(),m['shuffled'][0],atol=1.e-12)
            np.testing.assert_allclose((d-1)/len(c)*np.var(x,0,ddof=1).sum(),m['uniform'][0],atol=1.e-12)


if __name__=='__main__':
    torch.set_num_threads(1)
    check_formula()
    check_actor()
    print('PASSED 35 enumerated vector variances, analytic vs autograd full model and all eight quota layouts')
