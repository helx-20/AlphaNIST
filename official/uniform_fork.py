"""Sensitivity check on the same catalog, sampling slots uniformly within task."""
import torch


class UniformStarts:
    def __init__(self, cells, lanes, seed):
        self.n = lanes
        self.device = cells.device
        self.counts = torch.zeros_like(cells,dtype=torch.long)
        self.g = torch.Generator(device=cells.device).manual_seed(seed)
        self.pools = [torch.where(cells%5==t)[0] for t in range(5)]
        if any(len(p)==0 for p in self.pools):
            raise ValueError('Expected nonempty five-task pools')

    def draw(self):
        def ids(m):
            return torch.randint(m,(self.n,),generator=self.g,device=self.device)
        task=ids(5)
        draws=torch.stack([pool[ids(len(pool))] for pool in self.pools])
        return draws.gather(0,task[None]).squeeze(0)

    def attach(self, acc):
        reset = acc._sampler.reset
        def explicit(*,env_ids):
            requested=self.draw()
            result=reset(env_ids=env_ids,state_ids=requested)
            actual=result.torch if hasattr(result,'torch') else result
            selected=requested[env_ids]
            torch._assert_async((actual[env_ids]==selected).all(),'Explicit slot mismatch')
            self.counts.index_add_(0,selected,torch.ones_like(selected))
            return result
        acc._sampler.reset=explicit
        return reset
