"""Shared start table, a frozen two-worker score and pre-action audit records."""
import os
from pathlib import Path

import torch
import torch.distributed as dist

from cause_risk import network
from pool_catalog import check,location,SEEDS,SIZE,WIDTH,REFERENCE
from pool_draw import PoolStarts
from pool_split import Tickets
from run_event import event
from search_trial import Trial,SAFETY,START
from state_risk import load,digest
from target_training import TargetTraining,fingerprint
from tree_slots import SlotAudit


BANK='7b956cb0825e03b34334a2fb22e755da6a4b03bc908b2db01a630fb32d00f1b4'


def install_bank(acc,env):
    root=Path(os.environ['NIST_RISK_PREFIX']).parent.parent
    bank=check(root,BANK)
    assert acc.success_monitor is None and acc._sampler is None and not acc.precollecting_phase
    assert acc.state_data.shape==(8192,72) and env.num_envs==WIDTH
    acc.state_data=bank['state'].to(env.device)
    acc.state_cell_indices=bank['cells'].to(env.device)
    acc._state_target_size=SIZE
    acc.pool_bank=bank
    event('POOL_TABLE',env.cfg.seed,BANK,SIZE)


@torch.no_grad()
def predictions(x,path,summary):
    assert x.shape==(SIZE,294) and x.dtype==torch.float32 and x.device.type=='cpu'
    assert torch.isfinite(x).all() and digest(path)==SAFETY
    assert load(path)['summary']['sampling']['k']==63
    with torch.random.fork_rng(devices=[]):
        net=network(path,summary)
        y=torch.cat([net(part).softmax(1) for part in x.split(8192)])
    assert y.shape==(SIZE,3) and (y>=0).all() and (y<=1).all()
    torch.testing.assert_close(y.sum(1),torch.ones(SIZE),atol=3.e-7,rtol=0)
    return y


def average(first,second):
    assert all(x.shape==(SIZE,3) and x.dtype==torch.float32 for x in (first,second))
    return (first[:,1:].double().sum(1)+second[:,1:].double().sum(1))*.5


def fixed_scores(root,seed,trial,x,y):
    folder=location(root)
    stamp=os.environ['NIST_POOL_REFERENCE']
    path=folder/'reference.pt'
    if stamp=='create':
        assert trial.name=='poolplain' and trial.updates==36
        with (folder/f'inputs-{seed}.pt').open('xb') as out:
            torch.save(dict(seed=seed,bank=BANK,model=SAFETY,features=x,prediction=y),out)
        dist.barrier()
        if seed==SEEDS[0]:
            files=[folder/f'inputs-{s}.pt' for s in SEEDS]
            parts=[load(p)['prediction'].clone() for p in files]
            with path.open('xb') as f:
                torch.save(dict(bank=BANK,model=SAFETY,parts=[digest(p) for p in files],
                                scores=average(*parts),predictions=parts),f)
        dist.barrier()
        stamp=digest(path)
    assert digest(path)==stamp
    data=load(path)
    assert data['bank']==BANK and data['model']==SAFETY
    assert torch.equal(data['scores'],average(*data['predictions']))
    err=float((data['predictions'][SEEDS.index(seed)]-y).abs().max())
    assert err<=1.e-4,('changed first-frame probe',err)
    return data['scores'],stamp,err


class PoolTarget(TargetTraining):
    def __init__(self,env,root,trial):
        from clone_state import Clone
        self.env=env
        self.raw=env.unwrapped
        self.physical=Clone(self.raw)
        self.acc=a=self.physical.acc
        self.seed=int(self.raw.cfg.seed)
        self.mode=trial.arm
        self.folder=trial.folder(root/'target20')
        self.dest=self.folder/f'{self.mode}-{self.seed}.pt'
        assert self.folder.is_dir() and not self.dest.exists()
        assert dist.is_initialized() and dist.get_world_size()==2
        assert self.seed==SEEDS[dist.get_rank()]
        self.bank=a.pool_bank
        self.sha=BANK
        assert self.bank['info']==dict(tasks=list(a.variant_names),tags=list(a.state_tag_names),assets=a.reset_assets)
        assert self.bank['report']['states']==fingerprint([a.state_data,a.state_cell_indices])
        material=self.bank['materials'][dist.get_rank()]
        assert material['seed']==self.seed
        self.material=material['material']
        for k in ('mu','friction'):
            v=getattr(self.physical,k)
            assert v.shape==material[k].shape and v.dtype==material[k].dtype
            v.copy_(material[k])
        assert fingerprint([self.physical.mu,self.physical.friction])==self.material
        self.combined=False
        self.tickets=Tickets() if self.mode=='tree' else None
        self.trace=torch.empty((trial.updates*32,6),device=env.device,dtype=torch.float64)
        self.lanes=torch.arange(1,WIDTH+1,device=env.device)

    def start_pool(self,scores,stamp,error):
        env=self.env
        a=self.acc
        self.draw=PoolStarts(a.state_cell_indices,self.seed+760000,scores)
        self.proposal=dict(reference=stamp,model=SAFETY,global_mass=.5)
        self.max_score_change=error
        self.support_changes=0
        a.episode_ratio=torch.ones_like(a.sampled_slots,dtype=torch.float32)
        self.draw.install(a)
        a.sampled_slots.fill_(-1)
        obs,_=env.reset()
        assert not self.raw.episode_length_buf.any() and not a.success_monitor.success_size.any()
        assert self.draw.total==WIDTH and (a.episode_ratio==1).all()
        assert fingerprint([self.physical.mu,self.physical.friction])==self.material
        self.slots=SlotAudit(a.state_cell_indices,a.state_tag_names)
        self.signature=fingerprint([a.sampled_slots]+[obs[k] for k in sorted(obs.keys())])
        self.first=a.sampled_slots.cpu().clone()
        a.target_training=self
        event('TARGET_START',self.mode,self.seed,BANK,self.signature,error,0,'age_zero')
        event('POOL_START',self.seed,stamp,self.material,fingerprint([self.draw.p,self.draw.q]))

    def before(self,tick,slots,lineage,w,root,age):
        # The next simulator step may auto-reset lanes before the trainer sees done.
        assert tick==self.draw.tick
        a=self.acc
        torch._assert_async(((slots==a._sampler.state_ids.torch)&
                             (slots==a._sampler.indices.torch)&(slots>=0)&(slots<SIZE)).all(),
                            'stale sampler state')
        torch._assert_async(((w>0)&(w<2.8)&(w==lineage*self.draw.ratio[slots])).all(),'bad pool mass')
        self.trace[tick]=torch.stack(((slots*self.lanes).sum(),(root*self.lanes).sum(),
                                      ((lineage*12).round().long()*self.lanes).sum(),
                                      (age*self.lanes).sum(),w.double().sum(),w.double().square().sum()))
        self.draw.tick=tick+1

    @torch.inference_mode()
    def save(self,ticks,*,folder=None):
        assert folder is None and ticks==len(self.trace)==self.draw.tick
        super().save(ticks)
        extra={} if self.tickets is None else self.tickets.data(ticks)
        with (self.folder/f'pool-{self.seed}.pt').open('xb') as f:
            torch.save(dict(seed=self.seed,bank=BANK,trace=self.trace.cpu(),**extra),f)


@torch.no_grad()
def enable(env,prefix,checkpoint,mode,*,catalog_seed=None):
    from priority import BalancedVariantScore
    from risk_start import probe
    trial=Trial.env()
    assert catalog_seed is None and mode==trial.arm and trial.name in ('poolplain','pooltree')
    prefix=Path(prefix)
    root=prefix.parent.parent
    ref=prefix.with_suffix('.pt')
    cause=prefix.with_name('StableEqual20.pt')
    assert digest(ref)==REFERENCE and digest(cause)==SAFETY
    summary=load(ref)['summary']
    # The score calibration belongs to the old classifier. PPO restores the official 54k state.
    assert summary['sha']=='95cc37b7206a80ddf1cd6890c95b71652fabf048fad1bb41a540fafec4fad0fd'
    assert digest(Path(checkpoint))==START
    target=PoolTarget(env,root,trial)
    a=target.acc
    sampler=a._sampler
    score,=sampler._scores
    assert type(score) is BalancedVariantScore and sampler._group_size==SIZE
    assert a.monitor_success_rate.numel()==SIZE
    rng=sampler._rng.numpy().copy()
    features=[]
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        net=network(cause,summary,env.device).requires_grad_(False)
        probe(env,a,net,features)
    assert (rng==sampler._rng.numpy()).all() and len(features)==SIZE//WIDTH
    x=torch.cat(features)
    y=predictions(x,cause,summary)
    scores,stamp,error=fixed_scores(root,target.seed,trial,x,y)
    if mode=='tree':
        a.split_net=net
        a.recursive_split=True
        event('CAUSE_START',target.seed,SAFETY,'safety')
    target.start_pool(scores,stamp,error)
