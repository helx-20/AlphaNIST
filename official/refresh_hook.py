"""Isolated hook for the 54k continuation. Only the environment classifier is updated."""
import json
import torch
import torch.distributed as dist

from refresh_fit import train,samples,signature
from refresh_samples import N,Reservoir,schedule
from state_risk import digest,load
from run_event import event


class Refresh:
    def __init__(self,trial,target,net,device,seed):
        assert trial.name=='mean' and trial.offset==1000 and target.mode=='tree'
        assert dist.get_world_size()==2 and trial.seeds[dist.get_rank()]==seed
        assert trial.stem.startswith('RefreshMean')
        self.net=net
        self.folder=target.folder
        self.rank=dist.get_rank()
        self.cohorts=schedule(trial.updates)
        self.samples=Reservoir(N,device,seed)
        self.index=0
        self.history=[]
        self.state=signature(net.state_dict())
        event('REFRESH_START',self.rank,self.state,*[c.at for c in self.cohorts])

    def active(self,tick):
        if self.index>=len(self.cohorts):
            return False
        c=self.cohorts[self.index]
        return c.start<=tick<c.at

    def observe(self,tick,obs,age,root):
        if self.active(tick):
            cloud=obs['perception'].reshape(N,768,3)[:,::16].flatten(1)
            self.samples.observe(torch.cat((obs['policy'],cloud),1),age,root)

    def copy(self,tick,src,dst):
        if self.active(tick):
            self.samples.copy(src,dst)

    def close(self,tick,root,age,slot,task,weight,done,failure,unsafe):
        if self.active(tick-1):
            self.samples.close(tick,self.cohorts[self.index],root,age,slot,task,weight,done,failure,unsafe)

    def update(self,tick):
        if self.index>=len(self.cohorts) or self.cohorts[self.index].at!=tick:
            return
        c=self.cohorts[self.index]
        paths=samples(self.folder,tick)
        payload=self.samples.collect(c)
        payload.update(rank=self.rank,network=self.state)
        with paths[self.rank].open('xb') as out:
            torch.save(payload,out)
        del payload
        dist.barrier()
        cpu=torch.random.get_rng_state()
        cuda=torch.cuda.get_rng_state()
        dest=self.folder/f'risk-{tick}.pt'
        model=self.net.state_dict()
        assert signature(model)==self.state
        if self.rank==0:
            event('REFRESH_FIT',tick)
            with torch.device('cpu'):
                data=train(model,paths,c)
            with dest.open('xb') as out:
                torch.save(data,out)
            with dest.with_suffix('.json').open('x') as out:
                json.dump(data['summary'],out,indent=2,allow_nan=False)
        dist.barrier()
        data=load(dest)
        stats=data['summary']
        assert stats['previous']==self.state and stats['at']==tick
        with torch.inference_mode():
            self.net.load_state_dict(data['model'])
        self.net.eval()
        self.state=signature(self.net.state_dict())
        assert stats['current']==self.state
        assert torch.equal(cpu,torch.random.get_rng_state())
        assert torch.equal(cuda,torch.cuda.get_rng_state())
        event('REFRESH_READY',self.rank,tick,self.state,digest(dest))
        self.history.append(self.state)
        self.index+=1
        dist.barrier()

    def finish(self):
        assert self.index==len(self.cohorts)==len(set(self.history))==2
        assert self.state==signature(self.net.state_dict())
        event('REFRESH_DONE',self.rank,*self.history)
