"""Rank-local systematic resampling of feedforward steps after GAE."""
import torch
import torch.distributed as dist


def indices(weight, generator, *,both=False):
    n=weight.numel()
    order=torch.randperm(n,device=weight.device)
    cdf=weight.reshape(-1)[order].double().cumsum(0)
    # Use a separate stream for the offset. Equal weights recover randperm exactly.
    offset=torch.rand((),device=weight.device,dtype=torch.float64,generator=generator)
    grid=(torch.arange(n,device=weight.device,dtype=torch.float64)+offset)*(cdf[-1]/n)
    drawn=order[torch.searchsorted(cdf,grid,right=True).clamp_max(n-1)]
    return (order,drawn) if both else drawn


class RiskDraw:
    def __init__(self,storage,seed,*,coverage=None,loss=False):
        self.coverage=coverage
        self.loss=loss
        self.st=storage
        shape=(storage.num_transitions_per_env,storage.num_envs)
        self.weights=torch.empty(shape,device=storage.device)
        self.tasks=torch.empty_like(self.weights,dtype=torch.long)
        self.failed=torch.empty_like(self.weights,dtype=torch.bool)
        self.counts=torch.zeros((5,2),device=storage.device,dtype=torch.long)
        self.gen=torch.Generator(device=storage.device).manual_seed(seed)
        self.cursor=0
        self.total=0
        self.trace=[]

    def record(self,cells,w,failed):
        i=self.cursor
        self.weights[i].copy_(w)
        self.tasks[i].copy_(cells%5)
        self.failed[i].copy_(failed)
        self.cursor+=1

    def batches(self,num_mini_batches,num_epochs=8):
        s=self.st
        n=self.weights.numel()
        assert s.training_type=='rl' and self.cursor==s.num_transitions_per_env
        assert 1<=num_mini_batches<=n
        assert not self.loss or n%num_mini_batches==0
        order,drawn=indices(self.weights,self.gen,both=True)
        idx=order if self.loss else drawn
        w=self.weights.double()
        torch._assert_async((torch.isfinite(w)&(w>0)).all(),'invalid rollout weights')
        normalized=w.flatten()*(n/w.sum())
        if self.coverage is not None:
            self.coverage.consume(self.failed,self.weights,drawn,normalized)
        tasks=self.tasks.flatten()[idx]
        fail=self.failed.flatten()[idx].long()
        self.counts.index_add_(0,tasks,torch.stack((torch.ones_like(fail),fail),1)*num_epochs)
        # Log after drawing, without touching either RNG. Repeated indices have
        # the same value in the presence mask, regardless of their multiplicity.
        present=torch.zeros_like(self.failed.flatten())
        present.index_fill_(0,idx,True)
        unique=(present & self.failed.flatten()).sum()
        expected=self.failed.sum().double() if self.loss else n*(w*self.failed).sum()/w.sum()
        self.trace.append(torch.stack((self.failed.sum(),fail.sum()*num_epochs,unique,expected)))
        # Match the installed runner: reuse one index sequence across all epochs.
        fields=dict(observations=s.observations,actions=s.actions,values=s.values,
                    advantages=s.advantages,returns=s.returns,old_actions_log_prob=s.actions_log_prob)
        flat={name:x.flatten(0,1) for name,x in fields.items()}
        params=[x.flatten(0,1) for x in s.distribution_params]
        for _ in range(num_epochs):
            for j in range(num_mini_batches):
                sel=idx[j*n//num_mini_batches:(j+1)*n//num_mini_batches]
                batch=s.Batch(**{name:x[sel] for name,x in flat.items()},
                              old_distribution_params=tuple(x[sel] for x in params))
                if self.loss:
                    batch.loss_weight=normalized[sel].float()
                yield batch
        self.cursor=0
        self.total+=n*num_epochs

    def finish_update(self,ticks,multi,primary):
        if self.cursor:
            raise RuntimeError('PPO did not consume weighted minibatches')
        if ticks%3200==0:
            trace=torch.stack(self.trace)
            if multi:
                dist.all_reduce(self.counts)
                dist.all_reduce(trace)
            assert trace[:,1].sum().item()==self.counts[:,1].sum().item()
            assert self.counts[:,0].sum().item()==self.total*(dist.get_world_size() if multi else 1)
            if primary:
                print('RISK_DRAWS',ticks,self.counts.tolist(),flush=True)
                print('RISK_TRACE',ticks,trace.tolist(),flush=True)
            self.trace.clear()
            self.counts.zero_()
            self.total=0
