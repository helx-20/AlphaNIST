from types import SimpleNamespace
import torch
from balance_feature import Pool,Feature
from balance_pool import staged,partitions


class Obs(dict):
    def __getitem__(self,t):
        if type(t)==str:
            return super().__getitem__(t)
        return {n:v[t] for n,v in self.items()}


class Small(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.distribution=torch.nn.Module()
        self.distribution.std_param=torch.nn.Parameter(torch.rand(8)+.3)
        self.model=torch.nn.Sequential(torch.nn.Linear(37,48),torch.nn.SiLU(),torch.nn.Linear(48,8))

    def forward(self,obs,stochastic_output=True):
        self.output_mean=self.model(obs['a'])
        self.output_std=self.distribution.std_param.expand_as(self.output_mean)
        self.dist=torch.distributions.Normal(self.output_mean,self.output_std)
        self.output_entropy=self.dist.entropy().sum(-1)
        return self.dist.sample()

    def get_output_log_prob(self,a):
        return self.dist.log_prob(a).sum(-1)


@torch.no_grad()
def test(device='cpu'):
    torch.manual_seed(74)
    t,n=8,64
    actor=Small().to(device)
    s=SimpleNamespace(step=t)
    alg=SimpleNamespace(storage=s,actor=actor,entropy_coef=.006)
    d=SimpleNamespace(weights=torch.ones((t,n),device=device),cursor=t,loss=True)
    pool=Pool()
    for j in range(4):
        d.weights.uniform_(.025,1.95)
        d.tasks=torch.randint(0,5,(t,n),device=device)
        d.failed=torch.rand(t,n,device=device)<.05
        s.observations=Obs(a=torch.randn(t,n,37,device=device))
        s.actions=torch.stack([actor(s.observations[i]) for i in range(t)])
        s.actions_log_prob=torch.empty(t,n,1,device=device)
        for i in range(t):
            actor(s.observations[i])
            s.actions_log_prob[i,:,0]=actor.get_output_log_prob(s.actions[i])
        s.distribution_params=(s.actions*.8+1,s.actions*0+1)
        for key in ('values','advantages','rewards','returns'):
            setattr(s,key,torch.randn(t,n,1,device=device))
        s.dones=d.failed.unsqueeze(-1).clone()
        pool.keep(s,d)
    feat=Feature(actor)
    acc=None
    raw=[]
    for k in range(4):
        pool.replay(s,d,list(range(k*n,(k+1)*n)))
        state=torch.get_rng_state().clone()
        g,z,gap=feat.fixed(alg,d,pool,True)
        assert torch.equal(state,torch.get_rng_state())
        raw.append(z)
        assert gap<1e-4
        acc=g if acc is None else acc+g
    ind,_=partitions(*staged(torch.cat(raw,0),pool.aux()),61)
    for rule,ix in ind.items():
        b=torch.zeros_like(acc)
        for row in ix:
            pool.replay(s,d,row)
            assert torch.equal(s.dones.squeeze(-1),d.failed)
            assert abs(float(s.advantages.std())-1)<1e-5
            g,_,_=feat.fixed(alg,d,pool,False)
            b+=g
        torch.testing.assert_close(acc,b,rtol=1e-5,atol=1e-6)
    assert all(p.grad is None for p in actor.parameters())
    print(device,'column identity, derivative projection, RNG, four-to-one sum passed')


if __name__=='__main__':
    torch.set_num_threads(1)
    test()
    if torch.cuda.is_available():
        test('cuda')
