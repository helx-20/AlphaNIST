"""Uniform temporal samples at a fixed count per clean training episode."""
import hashlib
import json
import torch


def sample_steps(length,k,generator):
    """Take complete cycles plus a uniform subset without replacement."""
    assert length.ndim==1 and length.dtype==torch.long and (length>0).all() and k>0
    starts=length.cumsum(0)-length
    # Process equal lengths together. This avoids a padded episodes x horizon array.
    value,order=length.sort(stable=True)
    sizes,totals=value.unique_consecutive(return_counts=True)
    result=torch.empty((len(length),k),dtype=torch.long)
    for size,ids in zip(sizes.tolist(),order.split(totals.tolist()),strict=True):
        cycles,remainder=divmod(k,size)
        if cycles:
            result[ids,:cycles*size]=torch.arange(size).repeat(cycles)
        if remainder:
            priority=torch.rand(len(ids),size,dtype=torch.float64,generator=generator)
            result[ids,cycles*size:]=priority.topk(remainder,dim=1,largest=False).indices
    assert (result>=0).all() and (result<length[:,None]).all()
    return (result+starts[:,None]).flatten()


def moments(x,index,chunk=16384):
    """Unbiased sample std and mean over selected rows without a second feature bank."""
    total=0
    mean=torch.zeros(x.shape[1],dtype=torch.double)
    ss=torch.zeros_like(mean)
    for part in index.split(chunk):
        var,mu=torch.var_mean(x[part],dim=0,correction=0)
        change=mu.double()-mean
        n=len(part)
        ss+=var.double()*n+change.square()*(total*n/(total+n))
        mean+=change*(n/(total+n))
        total+=n
    assert total==len(index)>1
    return (ss/(total-1)).sqrt().to(x.dtype),mean.to(x.dtype)


class EpisodeDraw:
    def __init__(self,folders,y,k=63,seed=73563):
        self.k=k
        self.seed=seed
        self.y=y
        self.length=torch.cat([torch.tensor(row['length'],dtype=torch.long) for f in folders
                              for row in json.loads((f/'index.json').read_text())['trials']])
        assert self.length.sum()==len(y) and (self.length<=375).all()
        target=y[self.length.cumsum(0)-1]
        assert torch.equal(target.repeat_interleave(self.length),y)
        self.steps=torch.bincount(target,minlength=3)*k
        self.meta=dict(k=k,base_seed=seed,steps_per_epoch=self.steps.tolist(),rows=int(self.steps.sum()),
                       original_steps=len(y),seed_rule='base_seed + epoch (one-based)',
                       normalization='first training draw',validation='all original steps',
                       draw='whole cycles then a uniform remainder without replacement',
                       short_by_class=torch.bincount(target[self.length<k],minlength=3).tolist(),
                       distinct_per_epoch=int(self.length.clamp(max=k).sum()),epoch_index_sha=[])
        print('EQUAL_EPISODES',self.meta,flush=True)

    def draw(self,epoch):
        assert epoch==1+len(self.meta['epoch_index_sha'])
        index=sample_steps(self.length,self.k,torch.Generator().manual_seed(self.seed+epoch))
        assert torch.equal(torch.bincount(self.y[index],minlength=3),self.steps)
        sha=hashlib.sha256(index.numpy()).hexdigest()
        self.meta['epoch_index_sha'].append(sha)
        print('EPISODE_DRAW',epoch,len(index),sha,flush=True)
        return index
