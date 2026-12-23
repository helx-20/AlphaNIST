"""Immutable full-catalog draw law and reset log keyed by the next action."""
import torch

from pool_catalog import WIDTH,score_table
from target_reset import TestStarts


class PoolStarts(TestStarts):
    def __init__(self,cells,seed,risk):
        self.seed=seed
        self.task=cells.long()%5
        p,q=score_table(cells.cpu(),risk)
        cdf=q.cumsum(0)
        assert (cdf.diff()>0).all() and abs(float(cdf[-1])-1)<1.e-10
        cdf[-1]=1.
        self.p,self.q,self.cdf=[x.to(cells.device) for x in (p,q,cdf)]
        self.ratio=(self.p/self.q).float()
        assert self.ratio.max()*4/3<2.8
        self.generator=torch.Generator(device=cells.device).manual_seed(seed)
        self.counts=torch.zeros_like(cells,dtype=torch.long)
        self.total=self.tick=0
        self.buffer=self.counts[:0]
        self.tape=[]
        self.requests=[]
        self.guided=True

    def draw(self,n):
        assert 0<=n<=WIDTH
        if len(self.buffer)<n:
            u=torch.rand(65536,device=self.q.device,dtype=torch.float64,generator=self.generator)
            self.tape.append(u)
            self.buffer=torch.cat((self.buffer,torch.searchsorted(self.cdf,u,right=True)))
        result,self.buffer=self.buffer[:n],self.buffer[n:]
        self.total+=n
        self.counts.index_add_(0,result,torch.ones_like(result))
        return result

    def install(self,acc):
        sampler=acc._sampler
        assert sampler._group_size==len(self.task)
        # No random fallback. The official selector sees explicit IDs on every reset.
        # The unused adaptive scores would otherwise scan 262144 slots on every call.
        sampler._scores=()
        self.attach(acc,record_weight=False)
        reset=sampler.reset
        def logged(*,env_ids):
            result=reset(env_ids=env_ids)
            slot=sampler.state_ids.torch[env_ids]
            torch._assert_async((sampler.invalid_requests.torch[env_ids]==0).all(),'unresolved pool reset')
            torch._assert_async((sampler.indices.torch[env_ids]==slot).all(),'invalid pool index')
            self.requests.append(torch.stack((self.tick*WIDTH+env_ids.long(),slot),1).int())
            return result
        sampler.reset=logged

    def audit(self):
        summary=super().audit()
        summary.update(uniforms=torch.cat(self.tape)[:self.total].cpu().clone(),
                       resets=torch.cat(self.requests).cpu(),tick=self.tick)
        assert summary['resets'].shape==(self.total,2)
        return summary
