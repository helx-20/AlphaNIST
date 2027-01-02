"""Frozen policies with one common pre-action risk threshold and one full-batch action draw."""
import copy
import math
from noise_law import apply

import torch

from state_risk import Risk,digest,load

MODES=('step','start')
STATE=('success','safety','timeout')


def select(score,level,mode,first=None):
    """Equality and scores below the threshold always use the old policy."""
    assert mode in MODES and math.isfinite(level) and -1<=level<=1
    if mode=='start' and first is not None:
        assert first.dtype==torch.bool and first.shape==score.shape
        return first
    return score>level


def features(obs):
    n=len(obs['policy'])
    assert obs['policy'].shape==(n,150)
    cloud=obs['perception'].reshape(n,768,3)[:,::16].flatten(1)
    return torch.cat((obs['policy'],cloud),1)


def combine(old,new,use_new):
    """Draw once, after selecting both parameters per lane. Preserve the original lane order."""
    (m0,s0),(m1,s1)=old,new
    assert m0.shape==m1.shape==s0.shape==s1.shape==(len(use_new),8)
    assert use_new.shape==(len(m0),) and use_new.dtype==torch.bool
    mask=use_new[:,None]
    mean=torch.where(mask,m1,m0)
    scale=torch.where(mask,s1,s0)
    return torch.distributions.Normal(mean,scale,validate_args=False).sample()


def parameters(actor,obs):
    # Each complete actor applies its own observation normalization and its own scale clamp.
    assert not actor.training and not actor.is_recurrent and actor.distribution.std_type=='scalar'
    actor.distribution.update(actor(obs,stochastic_output=False))
    return actor.distribution.params


def act(old,new,obs,mask,verify=False):
    if verify:
        devices=[mask.device.index] if mask.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            a0=old(obs,stochastic_output=True)
        with torch.random.fork_rng(devices=devices):
            a1=new(obs,stochastic_output=True)
    p,q=parameters(old,obs),parameters(new,obs)
    if verify:
        for a,(_,s) in ((old,p),(new,q)):
            d=a.distribution
            assert torch.equal(s,(d.std_param.clamp(*d.std_range)*.4).expand_as(s))
    chosen=combine(p,q,mask)
    if verify:
        assert torch.equal(chosen,torch.where(mask[:,None],a1,a0)), 'Action stream differs from native actors'
    return chosen


class Router:
    def __init__(self,actor,other,risk,level,mode,device,n):
        assert mode in MODES and math.isfinite(level) and -1<=level<=1
        self.level,self.mode=level,mode
        self.old=actor
        self.new=copy.deepcopy(actor)
        self.new.load_state_dict(load(other)['actor_state_dict'],strict=True)
        self.new.eval()
        self.scales=[]
        for a in (self.old,self.new):
            dist=a.distribution
            apply(dist)
            self.scales.append((dist.std_param.detach().clamp(*dist.std_range)*0.4).cpu().tolist())
        assert all(len(v)==8 and min(v)>0 and all(map(math.isfinite,v)) for v in self.scales)
        with torch.random.fork_rng(devices=[0] if torch.device(device).type=='cuda' else []):
            self.net=Risk(3)
        bundle=load(risk)
        # rolling_samples.label order: success, safety, pure timeout.
        assert bundle['summary']['at']==128000
        assert bundle['summary']['current']=='ff85c1f28bf0540ecd2edd5e029c2a8c9386c1f1b2cddd96fdc08c326a7ccce9'
        self.net.load_state_dict(bundle['model'],strict=True)
        self.net.to(device).eval()
        self.scores=torch.empty((375,n),device=device,dtype=torch.float32)
        self.picks=torch.empty_like(self.scores,dtype=torch.bool)
        self.at=0

    def forward(self,t,obs):
        assert t==self.at and not torch.is_grad_enabled()
        y=self.net(features(obs)).softmax(1)
        score=(y[:,1]+y[:,2]).clamp_max(1.)
        assert score.dtype==self.scores.dtype
        mask=select(score,self.level,self.mode,self.picks[0] if t else None)
        self.scores[t].copy_(score)
        self.picks[t].copy_(mask)
        self.at+=1
        return act(self.old,self.new,obs,mask,verify=t in (0,1,80,374))

    def save(self,path,keep,length):
        assert self.at==375 and length.shape==keep.shape==self.scores.shape[1:]
        # No retained frames after the first terminal, or from a solver-fault episode.
        active=keep[:,None]&(torch.arange(375,device=keep.device)<length[:,None])
        score=self.scores.T[active].contiguous().cpu()
        pick=self.picks.T[active].contiguous().cpu()
        assert len(score)==int(length[keep].sum()) and torch.isfinite(score).all()
        assert 0<=score.min()<=score.max()<=1
        with path.open('xb') as f:
            torch.save(dict(score=score,new=pick),f)
        self.at=0
        return dict(scales=self.scales,sha=digest(path),actions=len(pick),new=int(pick.sum()),verified=[0,1,80,374])
