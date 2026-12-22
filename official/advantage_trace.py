"""Read only the completed rollout immediately before the full weighted PPO loss."""
from pathlib import Path

import torch

from run_event import event
from search_trial import SCORED,ONLINE


FIELDS=('returns_minus_values','advantage','weight')


class Trace:
    """One float32 ledger per worker. Never change the minibatches or the RNG."""
    def __init__(self,folder,trial,seed,storage):
        assert trial.name in (*SCORED,*ONLINE) and seed in trial.seeds
        self.seed=int(seed)
        self.name=trial.stem
        self.path=Path(folder)/f'advantages-{seed}.pt'
        assert not self.path.exists()
        self.shape=(storage.num_transitions_per_env,storage.num_envs)
        # Allocate once in host memory. Transfer one 1.5 MiB matrix per production update.
        self.data=torch.empty((trial.updates,len(FIELDS),*self.shape),device='cpu',dtype=torch.float32)
        self.n=0

    @torch.inference_mode()
    def read(self,tick,storage,draw):
        assert tick==(self.n+1)*self.shape[0] and storage.step==draw.cursor==self.shape[0]
        assert draw.loss and draw.st is storage
        adv=storage.advantages
        assert adv.shape==storage.returns.shape==storage.values.shape==self.shape+(1,)
        assert draw.weights.shape==self.shape
        sample=torch.stack(((storage.returns-storage.values)[...,0],adv[...,0],draw.weights))
        assert sample.dtype==self.data.dtype
        self.data[self.n].copy_(sample)
        self.n+=1

    def save(self,tick):
        assert self.n==len(self.data) and tick==self.n*self.shape[0]
        with self.path.open('xb') as out:
            torch.save(dict(seed=self.seed,name=self.name,fields=list(FIELDS),data=self.data),out)
        event('ADVANTAGE_TRACE',self.name,self.seed,tick)
