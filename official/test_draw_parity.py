"""Compare a full generator cycle against installed RSL-RL, on CPU."""
import torch
from tensordict import TensorDict
from rsl_rl.storage import RolloutStorage
from risk_draw import RiskDraw

torch.set_num_threads(2)
torch.manual_seed(731)
n=64
obs=TensorDict(dict(policy=torch.zeros(n,150),perception=torch.zeros(n,2304),
                    extra_critic=torch.zeros(n,17)),batch_size=[n])
s=RolloutStorage('rl',n,32,obs,(8,))
for x in [*s.observations.values(),s.actions,s.values,s.advantages,s.returns,s.actions_log_prob]:
    x.normal_()
s.distribution_params=(torch.randn_like(s.actions),torch.rand_like(s.actions))
d=RiskDraw(s,112)
for _ in range(32):
    d.record(torch.arange(n)%35,torch.ones(n),torch.arange(n)%3==0)
rng=torch.get_rng_state()
ref=list(s.mini_batch_generator(4,5))
after=torch.get_rng_state()
torch.set_rng_state(rng)
actual=list(d.batches(4,5))
assert torch.equal(after,torch.get_rng_state()) and len(actual)==20
for a,b in zip(ref,actual,strict=True):
    assert vars(a).keys()==vars(b).keys()
    for key,x in vars(a).items():
        y=getattr(b,key)
        if isinstance(x,TensorDict):
            assert x.keys()==y.keys() and x.batch_size==y.batch_size
            for name,v in x.items():
                assert torch.equal(v,y[name])
        else:
            torch.testing.assert_close(x,y,rtol=0,atol=0)
print('PASS',len(actual),list(vars(ref[0])))
