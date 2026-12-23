"""Single-arm setup and runtime checks for matched training from 53,000."""
from dataclasses import dataclass
from pathlib import Path
import os
import shutil
import sys

import torch
import torch.distributed as dist
from state_risk import digest,load
from run_event import event
from light_split import TUNED,schedule
from protected_pool import RETAINED
from online_starts import MEMORY
from reset_strata import STRATA
from slot_prior import PRIORS,LONG_PRIORS
from risk_bands import BANDS
from joint_reset import ACROSS as JOINT
from cause_tilt import TILTS
from late_reset import LATE
from blend_starts import BLENDS
from task_capacity import CAPS

START='95cc37b7206a80ddf1cd6890c95b71652fabf048fad1bb41a540fafec4fad0fd'
SAFETY='426e2dbb4927af0f1f3024757a50d9baf0def03afa06d49e68872fe370099ea2'
SCORED=('score','quarter','mass','thin',*BLENDS,*CAPS)
ONLINE=('history','rms',*MEMORY,*PRIORS,*BANDS,*JOINT,*TILTS,*LATE,*STRATA,*LONG_PRIORS,'latetask')
METHODS=('ordinary','split','mean','reference','repeat',*ONLINE,*SCORED,*TUNED)


@dataclass(frozen=True)
class Trial:
    name:str
    first:int
    updates:int
    offset:int=0

    def __post_init__(self):
        assert self.name in METHODS
        if self.offset:
            assert self.offset==1000 and self.name in ('ordinary','split','mean')
            assert (self.first,self.updates) in ((68,5000),(974,36))
            return
        assert self.first in (66,966,970) or (70<=self.first<200 and self.first%2==0)
        if self.name in (*ONLINE,*BLENDS):
            assert self.updates==(128 if self.first==966 else 1000) and self.first!=970
        else:
            assert (self.first in (966,970))==(self.updates==36)
            assert self.updates in ((36,6000) if self.entropy else (36,1000))

    @property
    def entropy(self):
        return .006 if self.name in ('reference','repeat') else 0.

    @property
    def arm(self):
        return 'control' if self.name in ('ordinary','reference',*ONLINE) else 'tree'

    @property
    def seeds(self):
        return self.first,self.first+1

    @property
    def catalogs(self):
        return (66,67) if self.offset else self.seeds

    @property
    def control(self):
        return Trial('reference' if self.entropy else 'ordinary',self.first,self.updates,self.offset)

    @property
    def stem(self):
        family='Extend' if self.offset else 'Search'
        return f"{family}{self.name.capitalize()}S{self.first}U{self.updates}"

    def folder(self,root):
        return root/'search'/self.stem

    def reference(self,root):
        if self.offset:
            return root/'runA'
        if self.first in (66,966):
            return root/('checkA' if self.first==966 else 'runA')
        return self.control.folder(root)

    def prepare(self,root):
        """Create a clean catalog folder. Only a new control generates catalogs."""
        src=self.reference(root)
        dest=self.folder(root)
        assert not dest.exists() and not Path(self.stem+'.log').exists()
        names=[f'catalog-{s}.pt' for s in self.catalogs]
        if src!=dest:
            for seed,k in zip(self.catalogs,names,strict=True):
                assert load(src/k)['seed']==seed
                assert load(src/f'control-{seed}.pt')['bank']==digest(src/k)
        dest.mkdir(parents=True,exist_ok=False)
        if src!=dest:
            for k in names:
                shutil.copyfile(src/k,dest/k)
                assert digest(src/k)==digest(dest/k)
        return dest

    def check(self,root):
        src=self.reference(root)
        dest=self.folder(root)
        assert dest.is_dir()
        for s,origin in zip(self.seeds,self.catalogs,strict=True):
            cat=f'catalog-{origin}.pt'
            if src!=dest:
                assert digest(src/cat)==digest(dest/cat)
            else:
                assert self.arm=='control' and not (dest/cat).exists()
            for n in (f'{self.arm}-{s}.pt',f'coverage-{self.arm}-{s}.pt',f'proposal-{s}.pt',f'advantages-{s}.pt',
                      f'tree-{self.updates}-{s-self.first}.pt'):
                assert not (dest/n).exists()

    @classmethod
    def env(cls):
        t=cls(os.environ['NIST_SEARCH'],int(os.environ['NIST_SEARCH_FIRST']),
              int(os.environ['NIST_SEARCH_UPDATES']),int(os.getenv('NIST_LIGHT_OFFSET','0')))
        assert os.getenv('NIST_LIGHT')=='1' and bool(t.offset)==bool(os.getenv('NIST_EXTEND_LOCK'))
        assert os.environ['NIST_RISK_MODE']==t.arm and os.environ['NIST_PPO_REDUCTION']=='loss'
        assert os.environ['NIST_REWARD']=='five-official' and float(os.environ['NIST_CAP'])==0.
        assert not any(os.getenv(k) for k in ('NIST_WARM_CHECK','NIST_HALF','NIST_COMBINED','NIST_CONTROL_PROBE_MODEL'))
        prefix=Path(os.environ['NIST_RISK_PREFIX'])
        model=Path(os.environ['NIST_CONTINUE'])
        if t.offset:
            from extension_source import parent
            expected,_=parent(prefix.parent.parent/'target20',t,os.environ['NIST_EXTEND_LOCK'])
            assert model.resolve(strict=True)==expected.resolve(strict=True)
        else:
            assert digest(model)==START
        assert prefix.name=='StableScale20'
        dest=t.folder(prefix.parent.parent/'target20')
        assert Path(os.environ['NIST_TARGET_DIR']).resolve(strict=True)==dest.resolve(strict=True)
        if t.arm=='tree':
            assert digest(Path(os.environ['NIST_BRANCH_CAUSE']))==SAFETY
            assert Path(os.environ['NIST_SPLIT_AUDIT'])==dest/f'tree-{t.updates}'
        else:
            assert not os.getenv('NIST_SPLIT_AUDIT') and not os.getenv('NIST_BRANCH_CAUSE')
        return t


class Diagnostics:
    """No extra simulator actions. Count uncapped commands above the test limit."""
    def __init__(self,runner,runtime):
        self.trial=t=Trial.env()
        assert runner.is_distributed and dist.get_world_size()==2
        assert runner.current_learning_iteration==53001+t.offset
        assert runner.alg.entropy_coef==t.entropy
        self.seed=int(runner.env.unwrapped.cfg.seed)
        assert self.seed==t.seeds[dist.get_rank()]
        self.limit=runtime[0].clone()*.9
        assert self.limit.shape==(7,)
        self.counts=torch.zeros(2,dtype=torch.long,device=self.limit.device)
        self.pool=None
        if t.name in ('mean',*SCORED,*TUNED):
            if t.name in SCORED:
                from score_returns import ScoreReturns as ForkReturns
            elif t.name in RETAINED:
                from survival_returns import SurvivorReturns as ForkReturns
            else:
                from fork_returns import ForkReturns
            self.pool=(ForkReturns(runner.alg,schedule(t.name)[0]) if t.name in TUNED
                       else ForkReturns(runner.alg))
            runner.alg.compute_returns=self.pool.compute
        event('SEARCH_START',t.stem,self.seed,t.entropy,t.updates)

    def record(self,actions):
        assert actions.shape==(4096,8)
        self.counts[0]+=len(actions)
        self.counts[1]+=(actions[:,:7].abs()>self.limit).any(1).sum()

    def flush(self,tick):
        if tick%6400 and tick!=self.trial.updates*32:
            return
        u=tick//32
        pool=self.pool.summary(u) if self.pool is not None else [0,0,0.]
        assert tick==32*u and self.counts[0].item()==tick*4096
        event('SEARCH_TRACE',self.seed,u,self.counts.tolist()+pool)


if __name__=='__main__':
    root=Path(sys.argv[1])
    t=Trial(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
    assert len(sys.argv)==6 and sys.argv[5] in ('prepare','check')
    if sys.argv[5]=='prepare':
        t.prepare(root)
    t.check(root)
    print(t.stem,t.arm,t.folder(root))
