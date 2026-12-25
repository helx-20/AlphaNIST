"""Exercise path padding, repeated positions and mode restoration even on exceptions."""
import torch
from torch import nn
from types import SimpleNamespace
from single_cost import wide_paths,SignedProbe,precise


class Storage:
    def __init__(self,obs):
        self.data=obs

    def items(self):
        return self.data.items()

    def __getitem__(self,t):
        return {k:v[t] for k,v in self.data.items()}


class Actor(nn.Module):
    activation_checkpointing=False

    def __init__(self):
        super().__init__()
        self.input=nn.Sequential(nn.Linear(3,12),nn.ELU(),nn.Linear(12,2))
        self.distribution=nn.Module()
        self.distribution.std_param=nn.Parameter(torch.tensor([.1,.7]))

    def forward(self,obs,stochastic_output=False):
        assert torch.get_float32_matmul_precision()=='high'
        mu=self.input(obs['x'])
        if stochastic_output:
            d=torch.distributions.Normal(mu,self.distribution.std_param)
            self.d=d
            return d.sample()
        return mu

    def get_output_log_prob(self,a):
        return self.d.log_prob(a).sum(-1)


@torch.no_grad()
def test(device):
    torch.manual_seed(119)
    actor=Actor().to(device)
    obs=Storage(dict(x=torch.randn(32,4096,3,device=device)))
    a=[];m=[];lp=[]
    for t in range(32):
        sample=actor(obs[t],True)
        a.append(sample)
        m.append(actor.d.mean)
        lp.append(actor.get_output_log_prob(sample))
    mu=torch.stack(m)
    st=SimpleNamespace(actions=torch.stack(a),observations=obs,
                       values=torch.empty(32,4096,1,device=device),
                       distribution_params=(mu,actor.distribution.std_param.detach().expand_as(mu)),
                       actions_log_prob=torch.stack(lp))
    probe=SignedProbe(st,9,full_backward=True)
    for n in [128,7,1]:
        paths=torch.randint(0,4096,(n,32),device=device)
        paths[:,-3:]=0
        c=torch.randn(n,32,device=device)
        z=wide_paths(actor,st,paths,c,full_backward=True)
        assert torch.get_float32_matmul_precision()=='high'
        probe.accumulate(paths,c,z)
    snap=torch.get_rng_state() if device=='cpu' else torch.cuda.get_rng_state()
    r=probe.check(actor,st)
    assert torch.equal(snap,torch.get_rng_state() if device=='cpu' else torch.cuda.get_rng_state())
    assert r['paths']==136 and r['full_gap']==0. and r['full_relative']<1.e-5 and not r['both_zero']
    assert torch.get_float32_matmul_precision()=='high'
    print('padded path signed error',device,r['full_relative'])


if __name__=='__main__':
    old=torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('high')
    try:
        with precise():
            assert torch.get_float32_matmul_precision()=='highest'
            raise RuntimeError('intentional')
    except RuntimeError as err:
        assert str(err)=='intentional'
    assert torch.get_float32_matmul_precision()=='high'
    test('cpu')
    if torch.cuda.is_available():
        test('cuda')
    torch.set_float32_matmul_precision(old)
