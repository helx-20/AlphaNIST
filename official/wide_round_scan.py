from norm_draw import proposal
from wide_round_draw import proposal as fixed
import torch
d='cuda'
torch.manual_seed(147)
for n in [131072,262144,524288]:
 g=torch.randn(n,dtype=torch.double,device=d).exp()
 u=torch.rand(32768*20,dtype=torch.double,device=d)
 target=.9*g/g.sum()+.1/n
 for gen in [proposal,fixed]:
    cdf,q=gen(g)
    ref=torch.searchsorted(cdf,u,right=True)
    w=(n*q).reciprocal().float()
    z=[]
    for i in range(32):
        c,r=gen(g)
        b=(n*r).reciprocal().float()
        z.append(torch.stack([(cdf!=c).sum(),(q!=r).sum(),(w!=b).sum(),(b[ref]!=w[ref]).sum(),(torch.searchsorted(c,u,right=True)!=ref).sum()]))
    print(n,gen.__module__,float((target-q).abs().max()),torch.stack(z).amax(0).tolist())
