import torch
from types import SimpleNamespace
from risk_draw import RiskDraw,indices

torch.manual_seed(7)
g=torch.Generator().manual_seed(100)
w=torch.tensor([.1,.5,1.4,2.])
freq=torch.stack([indices(w,g) for _ in range(3000)]).flatten().bincount()/3000
torch.testing.assert_close(freq,w,rtol=0,atol=.04)
x=torch.arange(12).view(3,4,1)
s=SimpleNamespace(device='cpu',num_transitions_per_env=3,num_envs=4,training_type='rl',
                  Batch=SimpleNamespace,observations=x,actions=x+1,values=x+2,advantages=x+3,
                  returns=x+4,actions_log_prob=x+5,distribution_params=(x+6,x+7))
d=RiskDraw(s,88)
for i in range(3):
    d.record(torch.arange(4),torch.ones(4),torch.arange(4)==1)
torch.manual_seed(19)
expected=torch.randperm(12)
torch.manual_seed(19)
b=list(d.batches(5,2))
assert torch.equal(torch.cat([k.observations for k in b]).flatten(),expected.repeat(2))
for k in b:
    for i,v in enumerate([k.actions,k.values,k.advantages,k.returns,k.old_actions_log_prob,*k.old_distribution_params],1):
        assert torch.equal(v,k.observations+i)
assert d.counts[:,1].tolist()==[0,6,0,0,0]
d.finish_update(3200,False,False)
assert d.total==0 and d.cursor==0
print('PASS')
