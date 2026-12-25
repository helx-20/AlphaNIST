"""The scale operation, both paired contrasts and the degenerate endpoint case."""
import numpy as np
import torch
from sprint_noise import STD,ID,spec
from sprint_noise_report import BASE,NAMES,compare
from rank_sensitivity import draw_by_task

actor={STD:torch.linspace(.05,.75,8),'other':torch.linspace(-2.,2.,17)}
prior={k:v.clone() for k,v in actor.items()}
b=spec(actor,'a'*64)
new=b['actor_state_dict']
assert torch.equal(new[STD],prior[STD]*.6)
assert torch.equal(new['other'],actor['other'])
assert all(torch.equal(actor[k],prior[k]) and new[k].data_ptr()!=actor[k].data_ptr() for k in new)
for v in [torch.zeros(8),torch.ones(7),torch.full((8,),float('nan'))]:
    try:
        spec({STD:v},'a'*64)
        raise RuntimeError
    except AssertionError:
        pass

rng=np.random.default_rng(531)
slots=np.broadcast_to(np.arange(20)//2,(5,5,20))
def build():
    z=rng.integers(0,3,size=slots.shape)
    return dict(clean=z==0,safety=z==1,timeout=z==2,by100=(z==0)&(rng.random(size=z.shape)<.1))
p={n:build() for n in (ID,*BASE)}
stats=compare(p,slots,500)
values=np.stack([p[n]['clean'] for n in (ID,*BASE)],-1)
boot=draw_by_task(values,slots,500).mean(0)
contrast=boot[:,0:1]-boot[:,1:]
v=values.mean((0,1,2))*100
se=contrast.std(0,ddof=1)
q=np.quantile(np.max(abs(contrast-v[0]+v[1:])/se,axis=1),.95)
assert np.isclose(q,stats['critical'])
for i,name in enumerate(NAMES):
    row=stats['rows'][name]
    assert np.isclose(row['pp'],v[0]-v[i+1])
    assert np.isclose(row['se'],se[i])
    assert np.allclose(row['joint'],v[0]-v[i+1]+np.array([-1,1])*se[i]*q)
for n in BASE:
    p[n]=p[ID]
    assert compare(p,slots,100)['rows']['plain']['joint'] is None
assert compare(p,slots,100)['critical'] is None
print('sprint scale tests passed')
