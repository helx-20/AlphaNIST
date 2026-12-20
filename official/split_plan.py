"""Resample within a task at rollout boundaries, after the preceding GAE."""
import torch


def plan(task,age,weight,score,generator):
    # Never split a fresh reset or a previously resampled suffix.
    active=(age>0)&(weight==1)
    torch._assert_async(torch.isfinite(score).all(),'nonfinite split score')
    groups=[]
    for i in range(5):
        ids=torch.where(active&(task==i))[0]
        n=len(ids)//10
        ranked=ids[score[ids].argsort()]
        src=ranked.flip(0)[:n]
        low=ranked[:2*n].reshape(n,2)
        # Each pair retains either low-risk suffix with probability 1/2.
        coin=torch.randint(2,(n,),generator=generator,device=task.device)
        ix=torch.arange(n,device=task.device)
        groups.append(torch.stack((src,low[ix,coin],low[ix,1-coin]),1))
    return torch.cat(groups).T


def transfer(weight,last,src,dst,survivor):
    weight[src]=.5
    weight[dst]=.5
    weight[survivor]=2.
    # A staged checkpoint must wait for both descendants of its prefix.
    last[dst]=last[src]
