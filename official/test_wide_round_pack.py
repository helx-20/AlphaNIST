import torch
import wide_round_pack as p

torch.manual_seed(143)
n=4
p.WIDTH=55
x=torch.randn(n,2,4,2,p.WIDTH)
r=p.combine(x)
f=lambda key:torch.tensor(r[key],dtype=torch.double)
z=x.double()
for i in range(2):
    avg=z[:,:,:,i].mean(1).reshape(4*n,-1)
    assert torch.allclose(f('gram')[i].view(4*n,4*n),avg@avg.T,atol=1.e-9,rtol=0)
    assert torch.allclose(f('within')[i],(z[:,0,:,i]-z[:,1,:,i]).square().sum(-1)*.5,atol=1.e-9,rtol=0)
assert torch.allclose(f('length'),z.norm(dim=-1).movedim(-1,0),atol=1.e-9,rtol=0)
print('PACK_ROUND_OK')
