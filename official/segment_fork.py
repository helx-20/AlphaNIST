"""Pre-action, same-task split of a fixed-length continuation at a PPO rollout boundary."""
import os
from pathlib import Path
import torch

WIDTH=4096
PRIMARY=3840
WIDTH_AUX=WIDTH-PRIMARY
PERIOD=32
SOURCE='892f85b319d0e02f5b24e84b323f5da43a9123ca18567fdf0be1302635b88e49'


def selection(task,age,risk,primary=PRIMARY):
    assert task.shape==age.shape==risk.shape and task.ndim==1 and primary<len(task)
    assert torch.isfinite(risk).all() and task.min()>=0 and task.max()<5
    origins=[]
    destinations=[]
    for k in range(5):
        dst=torch.where(task[primary:]==k)[0]+primary
        if len(dst)==0:
            continue
        candidates=torch.where((task[:primary]==k)&(age[:primary]>0))[0]
        assert len(candidates)>=len(dst),(k,len(candidates),len(dst))
        src=candidates[risk[candidates].argsort(descending=True,stable=True)[:len(dst)]]
        origins.append(src)
        destinations.append(dst)
    s,d=torch.cat(origins),torch.cat(destinations)
    assert len(s)==len(task)-primary and torch.equal(task[s],task[d])
    assert s.unique().numel()==d.unique().numel()==len(d)
    return s,d


def begin(weight,src,dst,primary=PRIMARY):
    weight.fill_(1.)
    weight[src]=.5
    weight[dst]=.5
    assert float(weight.sum())==primary


class Fork:
    def __init__(self,target,cover,drawer,raw):
        from state_risk import Risk,load,digest
        from clone_state import Clone
        assert target.mode=='control' and raw.num_envs==WIDTH
        src=Path(os.environ['CLEAN_SCORE'])
        assert digest(src)==SOURCE
        with torch.random.fork_rng(devices=[]):
            net=Risk(3)
        net.load_state_dict(load(src)['model'],strict=True)
        self.model=net.to(raw.device).eval()
        self.target=target
        self.cover=cover
        self.drawer=drawer
        self.raw=raw
        self.clone=Clone(raw)
        self.acc=self.clone.acc
        self.w=self.acc.episode_ratio
        self.events=[]
        self.ends=torch.zeros(WIDTH,dtype=torch.long,device=raw.device)
        assert len(self.w)==WIDTH and self.w.eq(1.).all()
        self.src=self.dst=None
        self.saved=None

    @torch.no_grad()
    def open(self,tick,obs,last):
        assert tick%PERIOD==0 and self.drawer.cursor==0
        if tick==0:
            self.drawer.denominator=PERIOD*WIDTH
            return
        # Always retain the same primary lanes. A secondary lane is never promoted.
        self.drawer.denominator=PERIOD*PRIMARY
        age=self.raw.episode_length_buf
        task=self.acc.sampled_cells.long()%5
        cloud=obs['perception'].reshape(WIDTH,768,3)[:,::16].flatten(1)
        x=torch.cat((obs['policy'],cloud),1)
        p=self.model(x).softmax(1)[:,1:].sum(-1)
        s,d=selection(task,age,p)
        self.src,self.dst=s,d
        self.ends.zero_()
        slots=self.acc.sampled_slots
        self.saved=torch.stack((s,d,task[s],slots[s].long(),age[s].long())).T.clone()
        self.saved_risk=p[s].clone()
        self.clone.copy(s,d,obs)
        # Clone also copies state_ids. Complete the second live sampler index buffer.
        self.acc._sampler.indices.torch[d]=self.acc._sampler.indices.torch[s]
        assert torch.equal(self.acc._sampler.indices.torch,slots)
        self.cover.copy(s,d)
        last[d]=last[s]
        begin(self.w,s,d)
        assert (age[s]>0).all()
        for a in (age,slots,self.cover.root,last,self.clone.friction,self.clone.mu,self.clone.warm,
                  self.raw.action_manager.action,self.raw.action_manager.prev_action,*obs.values()):
            torch._assert_async((a[s]==a[d]).all(),'mismatched split copy')
        assert torch.equal(self.acc._sampler.state_ids.torch[d],slots[d])
        if not self.events:
            print('FORK_OPEN',self.target.seed,tick,len(s),float(self.w.sum()),float(p[s].mean()),flush=True)

    def check(self,tick,action,weight,slots):
        if tick<PERIOD:
            return
        s,d=self.src,self.dst
        if tick%PERIOD==0:
            torch._assert_async((action[s]!=action[d]).any(1).all(),'identical sampled actions on both paths')
        # The 1/2 credit is for the 32-step continuation, not for a physical episode.
        # Even after auto-reset multiply it by the new slot's own probability ratio.
        current=self.target.draw.ratio[slots]
        torch._assert_async((self.w*current==weight).all(),'stale restart ratio')
        torch._assert_async((self.w.sum()==PRIMARY)&(self.w[s]==.5).all()&(self.w[d]==.5).all(),'wrong segment mass')
        if tick%PERIOD==0:
            torch._assert_async((weight[s]==weight[d]).all(),'unequal split')
            self.initial=current[s].clone()

    def close(self,tick,done):
        if tick<=PERIOD:
            return
        self.clone.restore(done)
        self.ends.add_(done.long())
        if tick%PERIOD==0:
            s,d=self.src,self.dst
            self.events.append(torch.cat((self.saved.double(),
                  torch.stack((self.saved_risk,self.initial,self.ends[s],self.ends[d]),1).double()),1))
            self.w.fill_(1.)

    def save(self,ticks):
        x=torch.stack(self.events).cpu()
        assert x.shape==(ticks//PERIOD-1,WIDTH_AUX,9) and torch.isfinite(x).all()
        assert ((x[:,:,0]<PRIMARY)&(x[:,:,1]>=PRIMARY)&(x[:,:,4]>0)).all()
        with (self.target.folder/f'fork-{self.target.seed}.pt').open('xb') as f:
            torch.save(dict(rows=x,primary=PRIMARY,width=WIDTH,period=PERIOD,
                fields=['src','dst','task','slot','age','risk','origin','ends_a','ends_b']),f)
        print('FORK_END',self.target.seed,ticks,len(x)*WIDTH_AUX,int(((x[:,:,7]==0)^(x[:,:,8]==0)).sum()),flush=True)
