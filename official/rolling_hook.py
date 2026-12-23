"""Only the rank-local reset distribution changes, at the next scheduled refresh."""
import json
import os
from pathlib import Path
import torch
import torch.distributed as dist
from rolling_fit import train
from rolling_samples import N,Paths,schedule,live_rows,crosscheck
from rolling_law import snapshot
from refresh_fit import samples,signature
from state_risk import digest,load
from run_event import event


class Rolling:
    def __init__(self,trial,target,device,seed):
        from search_trial import SAFETY
        assert trial.name=='rolling' and trial.entropy==.006 and not trial.offset
        assert dist.get_world_size()==2 and trial.seeds[dist.get_rank()]==seed
        assert target.mode=='control' and target.draw.method==trial.name
        self.draw=target.draw
        self.info=self.draw.band_info
        path=Path(os.environ['NIST_RISK_PREFIX']).with_name('StableEqual20.pt')
        assert self.info['model']==digest(path)==SAFETY and self.info['seed']==seed
        assert 'versions' not in self.info
        self.info['versions']=[]
        self.model=load(path)['model']
        self.folder=target.folder
        self.rank=dist.get_rank()
        self.cohorts=schedule(trial.updates)
        self.samples=Paths(N,device,seed)
        self.index=0
        self.state=signature(self.model)
        event('ROLLING_START',self.rank,self.state,*[c.at for c in self.cohorts])

    def active(self,tick):
        if self.index>=len(self.cohorts):
            return False
        c=self.cohorts[self.index]
        return c.start<=tick<c.at

    def observe(self,tick,obs,age,root):
        if self.active(tick):
            cloud=obs['perception'].reshape(N,768,3)[:,::16].flatten(1)
            self.samples.observe(torch.cat((obs['policy'],cloud),1),age,root)

    def close(self,tick,*args):
        if self.active(tick-1):
            self.samples.close(tick,self.cohorts[self.index],*args)

    def update(self,tick):
        if self.index>=len(self.cohorts) or self.cohorts[self.index].at!=tick:
            return
        c=self.cohorts[self.index]
        paths=samples(self.folder,tick)
        payload=self.samples.collect(c)
        payload.update(rank=self.rank,network=self.state)
        ledger=live_rows(self.draw,c)
        n=crosscheck(payload,c,ledger,self.draw.cells)
        path=self.folder/f'ledger-{tick}-{self.rank}.pt'
        with path.open('xb') as out:
            torch.save(ledger,out)
        event('ROLLING_CHECK',self.rank,tick,n,digest(path))
        del ledger
        with paths[self.rank].open('xb') as out:
            torch.save(payload,out)
        del payload
        dist.barrier()
        cpu=torch.random.get_rng_state()
        cuda=torch.cuda.get_rng_state()
        dest=self.folder/f'risk-{tick}.pt'
        assert signature(self.model)==self.state
        if self.rank==0:
            event('ROLLING_FIT',tick)
            with torch.device('cpu'):
                data=train(self.model,paths,c)
            with dest.open('xb') as out:
                torch.save(data,out)
            with dest.with_suffix('.json').open('x') as out:
                json.dump(data['summary'],out,indent=2,allow_nan=False)
        dist.barrier()
        data=load(dest)
        stats=data['summary']
        assert stats['previous']==self.state and stats['at']==tick
        self.model=data['model']
        with torch.device('cpu'):
            v=snapshot(self.model,tick,self.draw.cells,self.info['features'])
        assert v['model']==stats['current'] and self.draw.ticks==tick and self.draw.boundaries[-1]<tick
        self.info['versions'].append(v)
        self.state=v['model']
        assert torch.equal(cpu,torch.random.get_rng_state())
        assert torch.equal(cuda,torch.cuda.get_rng_state())
        event('ROLLING_READY',self.rank,tick,self.state,digest(dest),v['first'],v['group_sha'])
        self.index+=1
        dist.barrier()

    def finish(self):
        versions=self.info['versions']
        assert self.index==len(self.cohorts)==len({v['model'] for v in versions})==2
        assert self.state==signature(self.model) and all(v['first'] in self.draw.boundaries for v in versions)
        event('ROLLING_DONE',self.rank,*[v['model'] for v in versions])
