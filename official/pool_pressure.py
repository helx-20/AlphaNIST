"""Frozen 54k exposure diagnostic. The four runs use the same reset and action random streams."""
import os
from pathlib import Path
import torch
import warp as wp
wp.config.enable_backward=False
from rsl_rl.runners import OnPolicyRunner

import five
from five_banks import OFFICIAL
from pool_runtime import BANK,install_bank
from pool_catalog import location,WIDTH
from pool_draw import PoolStarts
from pool_clone import MixedClone
from pool_split import plan
from light_split import transfer
from cause_risk import network
from search_trial import SAFETY
from state_risk import digest,load
from target_training import fingerprint
from temporal_rank import TemporalRank


ROOT=Path(os.environ['PRESSURE_ROOT'])
SOURCE='242054cd0010fae58c48d80e89ff604fa877b1950a543c9a50cad11d20882d1a'
native=five.configure


def configure(cfg,**kwargs):
    native(cfg,**kwargs)
    typ=cfg.events.reset_strategies.func
    pre=typ._precollect
    def collect(self,env,reset_term):
        pre(self,env,reset_term)
        assert 'NIST_RISK_PREFIX' not in os.environ
        os.environ['NIST_RISK_PREFIX']=str(ROOT/'rollouts'/'StableScale20')
        try:
            install_bank(self,env)
        finally:
            del os.environ['NIST_RISK_PREFIX']
    typ._precollect=collect


@torch.inference_mode()
def observe(self,**kwargs):
    from clone_state import Clone
    env=self.env
    raw=env.unwrapped
    seed=int(raw.cfg.seed)
    quota=int(os.environ['PRESSURE_DIVISOR'])
    assert quota in (0,50,100,200) and seed in (66,67)
    assert not self.is_distributed and self.current_learning_iteration==54001
    assert digest(Path(os.environ['NIST_CONTINUE']))==OFFICIAL and not os.getenv('NIST_SEARCH')
    assert env.num_envs==WIDTH and env.clip_actions is None and float(os.environ['NIST_CAP'])==0
    assert os.getenv('NIST_REWARD')=='five-official'
    actor=self.alg.actor.eval()
    flags=raw.termination_manager.get_term
    original=Clone(raw)
    a=original.acc
    table=a.pool_bank
    m=table['materials'][seed-66]
    assert m['seed']==seed
    original.mu.copy_(m['mu'])
    original.friction.copy_(m['friction'])
    assert fingerprint([original.mu,original.friction])==m['material']
    path=location(ROOT)/'reference.pt'
    assert digest(path)==SOURCE
    ref=load(path)
    assert ref['bank']==BANK and ref['model']==SAFETY
    draw=PoolStarts(a.state_cell_indices,seed+760000,ref['scores'])
    draw.install(a)
    a.sampled_slots.fill_(-1)
    obs,_=env.reset()
    assert not raw.episode_length_buf.any()
    initial=fingerprint([a.sampled_slots]+[obs[k] for k in sorted(obs.keys())])
    clone=MixedClone(raw)
    src=ROOT/'rollouts'/'StableEqual20.pt'
    assert digest(src)==SAFETY
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        net=network(src,load(src.with_name('StableScale20.pt'))['summary'],env.device).requires_grad_(False)
        rank=TemporalRank('softtime',src.with_name('StableAhead8.pt'),env.device)
    coin=torch.Generator(device=env.device).manual_seed(seed+820000)
    lanes=torch.arange(WIDTH,device=env.device)
    root=lanes.clone()
    lineage=torch.ones(WIDTH,device=env.device)
    totals=torch.zeros((5,10),dtype=torch.float64,device=env.device)
    transfers=torch.zeros(25,device=env.device,dtype=torch.long)
    failures=[]
    n=6400
    for tick in range(n):
        if quota and tick and tick%8==0:
            cloud=obs['perception'].reshape(WIDTH,768,3)[:,::16].flatten(1)
            x=torch.cat((obs['policy'],cloud),1)
            scores=rank.score(x,net(x).softmax(1)[:,1])
            task=a.sampled_cells%5
            p=plan(task,raw.episode_length_buf,lineage,scores,coin,quota=quota)
            if len(p.dst):
                s=p.src[p.owner]
                edge=(task[s]*5+task[p.dst]).long()
                transfers.index_add_(0,edge,torch.ones_like(edge))
                clone.copy(s,p.dst,obs)
                transfer(lineage,root,p)
        task=(a.sampled_cells%5).long()
        slots=a.sampled_slots.long().clone()
        age=raw.episode_length_buf.clone()
        w=(draw.ratio[slots]*lineage).double()
        torch._assert_async(((age==tick-root//WIDTH)&(w>0)&(w<2.8)).all(),'age or weight')
        draw.tick=tick+1
        obs,_,done,_=env.step(actor(obs,stochastic_output=True))
        torch._assert_async(~flags('solver_fault').any(),'SOLVER_FAULT')
        safety=flags('abnormal')|flags('assembly_contact_force')|flags('oob')
        done=done.bool()
        failed=done&~(flags('success')&~safety)
        by=torch.stack((torch.ones_like(w),done,failed,safety,w,w.square(),w*done,w*failed,w*safety,
                        (age<100)&done&~failed),1)
        totals.index_add_(0,task,by)
        sel=torch.where(failed)[0]
        failures.append(torch.stack((root[sel],slots[sel],task[sel],safety[sel],tick*WIDTH+sel,w[sel]),1))
        root=torch.where(done,(tick+1)*WIDTH+lanes,root)
        lineage.masked_fill_(done,1.)
        clone.restore(done)
        if (tick+1)%800==0:
            print('EXPOSURE',seed,quota,tick+1,int(totals[:,1].sum()),int(totals[:,2].sum()),flush=True)
    assert int(totals[:,0].sum())==n*WIDTH and int(totals[:,1].sum())+WIDTH==draw.total
    report=Path(os.environ['PRESSURE_REPORT'])
    final=torch.bincount((a.sampled_cells%5).long(),minlength=5)
    with report.open('xb') as f:
        torch.save(dict(seed=seed,quota=quota,model=OFFICIAL,bank=BANK,reference=SOURCE,
                        material=m['material'],initial=initial,steps=n*WIDTH,counts=totals.cpu(),
                        moves=transfers.cpu().view(5,5),last=final.cpu(),draws=draw.audit(),
                        failures=torch.cat(failures).cpu()),f)
    print('END_EXPOSURE',digest(report),flush=True)


if __name__=='__main__':
    five.configure=configure
    OnPolicyRunner.learn=observe
    import commit_guard
    commit_guard.install=lambda runner,factor:lambda:None
    import train
