"""Both workers agree on exact branch counts and change only future reset probabilities."""
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from catalog_memory import Prior,Ledger,calendar,DIVISORS,HALF
from pool_catalog import location,WIDTH,SIZE
from run_event import event
from state_risk import load,digest
from target_training import fingerprint


class History:
    def __init__(self,trial,target,device,seed):
        self.rank=dist.get_rank()
        assert dist.get_world_size()==2 and seed==trial.first+self.rank
        assert trial.name in DIVISORS and not trial.offset
        self.draw=target.draw
        self.seed=seed
        self.folder=target.folder
        self.flat=trial.name=='flatplain'
        self.changes=() if self.flat else calendar(trial.updates)
        self.j=0
        self.saved=[]
        path=location(Path(os.environ['NIST_RISK_PREFIX']).parent.parent)/'reference.pt'
        assert digest(path)==target.proposal['reference']
        self.score=load(path)['scores']
        if not self.flat:
            self.prior=Prior(self.score.numpy())
            self.ledger=Ledger(self.changes,SIZE,WIDTH,device)
        else:
            assert (self.draw.q==1./SIZE).all()
        event('HISTORY_START',seed,trial.name,HALF,DIVISORS[trial.name],*self.changes)

    def close(self,tick,root,slot,lineage,done,bad):
        if self.j<len(self.changes):
            self.ledger.observe(root,slot,lineage,done.bool(),bad.bool())

    def update(self,tick):
        if self.j>=len(self.changes) or tick!=self.changes[self.j]:
            return
        data=self.ledger.at(self.j).to(dtype=torch.int64)
        local=data.cpu()
        # Exact integer counts make the order of distributed reduction irrelevant.
        dist.all_reduce(data,op=dist.ReduceOp.SUM)
        assert self.j==len(self.draw.at) and len(self.draw.tables)==self.j+1
        tables=self.draw.tables
        law=tables[-1].cpu().numpy()
        previous=tables[-2].cpu().numpy() if self.j else None
        risk,record=self.prior.advance(tick,data.cpu().numpy(),law,previous)
        tv=self.draw.change(tick,torch.from_numpy(risk))
        table=self.draw.tables[-1]
        stamp=fingerprint([table])
        q=table.cpu().numpy()
        p=self.draw.p.cpu().numpy()
        record.update(table=stamp,tv=tv,expected=float(1./(p*p/q).sum()))
        self.saved.append(dict(local=local,update=record))
        event('HISTORY_READY',self.seed,tick,self.draw.total,stamp,tv)
        self.j+=1
        dist.barrier()

    def finish(self):
        assert self.j==len(self.changes)==len(self.saved)
        assert self.draw.at==list(self.changes)
        if not self.flat:
            assert self.draw.order[-1]<self.draw.total
        path=self.folder/f'history-{self.seed}.pt'
        with path.open('xb') as f:
            torch.save(dict(seed=self.seed,entries=self.saved,after=list(self.changes)),f)
        event('HISTORY_END',self.seed,digest(path),*self.draw.order)
