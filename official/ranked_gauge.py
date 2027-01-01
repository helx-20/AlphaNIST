"""Observe one ordinary PPO update at a time, after rank reduction and after norm clipping."""
import torch
import torch.distributed as dist


class Gauge:
    def __init__(self,alg,ids,w):
        self.alg=alg
        self.scale=alg.actor.distribution.std_param
        assert self.scale.shape==(8,) and self.scale.requires_grad and alg.entropy_coef==.006
        self.mass=w[ids].double().mean(1)
        assert self.mass.shape==(20,)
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
        weight=self.mass.clone()
        dist.all_reduce(weight)
        weight/=dist.get_world_size()
        p,raw=torch.stack(self.before).T
        q,clipped=torch.stack(self.after).T
        lo,hi=self.alg.actor.distribution.std_range
        entropy=-.006*weight/p.clamp(lo,hi)*((p>=lo)&(p<=hi))
        table=torch.stack((p,q,raw,clipped,weight,entropy,raw-entropy),dim=1).cpu()
        assert torch.isfinite(table).all() and (weight>0.).all()
        assert torch.equal(p[1:],q[:-1])
        assert abs(float(weight.mean())-1.)<1.e-7
        assert (raw*clipped>=0).all() and (clipped.abs()<=raw.abs()*(1+1.e-6)).all()
        return table.tolist()
