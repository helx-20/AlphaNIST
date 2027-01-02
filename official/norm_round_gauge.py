"""Scale gradient before and after clipping measured on the exact optimizer path."""
import torch
import torch.distributed as dist


class Gauge:
    def __init__(self,alg,draw):
        self.alg=alg
        self.draw=draw
        self.scale=alg.actor.distribution.std_param
        assert self.scale.shape==(8,) and self.scale.requires_grad
        self.before=[]
        self.after=[]

    @torch.no_grad()
    def reduced(self):
        s=self.scale
        self.before.append(torch.stack((s[3],s.grad[3])).detach().double().clone())

    @torch.no_grad()
    def moved(self):
        s=self.scale
        self.after.append(torch.stack((s[3],s.grad[3])).detach().double().clone())

    @torch.no_grad()
    def read(self):
        assert len(self.before)==len(self.after)==20
        weight=torch.stack(self.draw.weight).double().mean(1)
        dist.all_reduce(weight)
        weight/=dist.get_world_size()
        p,raw=torch.stack(self.before).T
        q,clipped=torch.stack(self.after).T
        lo,hi=self.alg.actor.distribution.std_range
        assert (torch.minimum(p,q)>lo).all() and (torch.maximum(p,q)<hi).all()
        entropy=-self.alg.entropy_coef*weight/p
        table=torch.stack((p,q,raw,clipped,weight,entropy,raw-entropy),dim=1).cpu()
        assert torch.isfinite(table).all() and (weight>0.).all()
        assert torch.equal(p[1:],q[:-1])
        assert (raw*clipped>=0).all() and (clipped.abs()<=raw.abs()*(1+1.e-6)).all()
        return table.tolist()
