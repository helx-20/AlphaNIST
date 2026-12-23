"""Update one classifier per two-worker run. Only draws and fork scores consume its output."""
import json
import os
from pathlib import Path
import torch
import torch.distributed as dist

from flow_fit import train
from flow_paths import Samples,schedule,N,check_law
from pool_catalog import location,SEEDS
from pool_runtime import average,BANK
from refresh_fit import signature,samples
from run_event import event
from search_trial import SAFETY
from state_risk import digest,load,Risk,predict
from target_training import fingerprint


@torch.no_grad()
def rescore(state,folder,proof):
    with torch.random.fork_rng(devices=[]):
        model=Risk(3)
    model.load_state_dict(state)
    model.eval()
    f=folder/'reference.pt'
    assert digest(f)==proof
    ref=load(f)
    assert ref['model']==SAFETY and ref['bank']==BANK
    outputs=[]
    for j,s in enumerate(SEEDS):
        path=folder/f'inputs-{s}.pt'
        assert digest(path)==ref['parts'][j]
        part=load(path)
        assert part['seed']==s and part['bank']==BANK and part['model']==SAFETY
        y=predict(model,part['features']).softmax(1)
        assert torch.isfinite(y).all()
        outputs.append(y)
        del part
    return average(*outputs)


class Feedback:
    def __init__(self,trial,target,device,seed):
        self.rank=dist.get_rank()
        assert trial.name in ('flowplain','flowtree') and not trial.offset and trial.entropy==.006
        assert dist.get_world_size()==2 and seed==SEEDS[self.rank]
        path=Path(os.environ['NIST_RISK_PREFIX']).with_name('StableEqual20.pt')
        assert digest(path)==SAFETY
        self.model=load(path)['model']
        self.state=signature(self.model)
        self.draw=target.draw
        self.folder=target.folder
        self.root=location(path.parent.parent)
        self.proof=target.proposal['reference']
        self.net=getattr(target.acc,'split_net',None)
        assert (self.net is not None)==(target.mode=='tree')
        if self.net is not None:
            assert signature(self.net.state_dict())==self.state
        self.cohorts=schedule(trial.updates)
        self.index=0
        self.samples=Samples(N,device,seed)
        event('FLOW_START',self.rank,self.state,*[c.at for c in self.cohorts])

    def active(self,tick):
        return self.index<len(self.cohorts) and self.cohorts[self.index].start<=tick<self.cohorts[self.index].at

    def copy(self,tick,src,dst):
        if self.active(tick):
            self.samples.copy(src,dst)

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
        payload=self.samples.collect(c)
        result=check_law(payload,c,self.draw.cells,self.draw)
        event('FLOW_PATHS',self.rank,tick,result['paths'],result['roots'],result['held'])
        files=samples(self.folder,tick)
        with files[self.rank].open('xb') as f:
            torch.save(dict(payload,rank=self.rank,network=self.state),f)
        del payload
        dist.barrier()
        cpu=torch.random.get_rng_state()
        cuda=torch.cuda.get_rng_state()
        path=self.folder/f'risk-{tick}.pt'
        if self.rank==0:
            event('FLOW_FIT',tick)
            with torch.device('cpu'):
                result=train(self.model,files,c)
                result['scores']=rescore(result['model'],self.root,self.proof)
            result['summary'].update(scores=fingerprint([result['scores']]),reference=self.proof)
            with path.open('xb') as f:
                torch.save(result,f)
            with path.with_suffix('.json').open('x') as f:
                json.dump(result['summary'],f,allow_nan=False,indent=2)
        dist.barrier()
        z=load(path)
        summary=z['summary']
        assert summary['previous']==self.state and summary['at']==tick and summary['reference']==self.proof
        assert summary['scores']==fingerprint([z['scores']])
        self.model=z['model']
        self.state=signature(self.model)
        assert self.state==summary['current']
        tv=self.draw.change(tick,z['scores'])
        if self.net is not None:
            self.net.load_state_dict(self.model,strict=True)
            assert signature(self.net.state_dict())==self.state
        assert torch.equal(cpu,torch.random.get_rng_state()) and torch.equal(cuda,torch.cuda.get_rng_state())
        event('FLOW_READY',self.rank,tick,self.state,digest(path),self.draw.total,tv)
        self.index+=1
        dist.barrier()

    def finish(self):
        assert self.index==2 and self.draw.at==[c.at for c in self.cohorts]
        assert self.draw.order[-1]<self.draw.total
        event('FLOW_END',self.rank,self.state,*self.draw.order)
