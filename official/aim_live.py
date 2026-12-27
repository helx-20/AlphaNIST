"""Teacher fixed at 72k. Only the advantage changes, never the sampled action."""
import os
from pathlib import Path
from hashlib import sha256
import torch
from focus_live import read_model,direction,score as score_base,ranking as ranking_base
from sense_actor import BUNDLE,SCALE,coefficients

BASE='ca3791cc5c99c418b90de1cbdbc31dbf0edd687ebb518340951896cc274bbef0'
ARMS={k:(False,False) for k in ('aimzero','aimstep','rayzero','raystep')}
LINEAR=tuple(ARMS)
SCOPE=('n','positive','negative','limited','u2','h','h2','ah','a2','sign_change')
MEASURES=('d2','parallel2','orthogonal2','residual2','desired2','u_d','above','defined',
          'axis_residual2','above_step','step_limited','work','before_cap2','d_parallel','length')
FIELDS=SCOPE+MEASURES


def ranking(tag):
    assert tag in ARMS
    return ranking_base('focusbase')


def score(tag,*args):
    assert tag in ARMS
    return score_base('focusbase',*args)


def constants(tag):
    assert tag in ARMS
    return tag.startswith('ray'),int(tag.endswith('step'))


def networks(path,device):
    from isaaclab_tasks.contrib.nist.config.agents.models import SimBaModel
    from tensordict import TensorDict
    from state_risk import load
    assert sha256(path.read_bytes()).hexdigest()==BASE
    ck=load(path)
    assert ck['iter']==72000
    dev=torch.device(device)
    slots=([dev.index if dev.index is not None else torch.cuda.current_device()] if dev.type=='cuda' else [])
    with torch.random.fork_rng(devices=slots),torch.device('cpu'):
        obs=TensorDict({'policy':torch.zeros((2,150)),'perception':torch.zeros((2,2304))},batch_size=[2])
        def create(name):
            enc=dict(perception=dict(class_name='isaaclab_tasks.contrib.nist.config.agents.models:MLPEncoder',
                        output_dim=128,hidden_dims=[256],activation='elu',last_activation='elu'))
            noise=dict(class_name='GaussianDistribution',std_type='scalar',init_std=1.)
            actor=name=='actor'
            net=SimBaModel(obs,{name:['policy','perception']},name,8 if actor else 1,activation='swish',
                        obs_normalization=True,encoder_cfg=enc,distribution_cfg=noise if actor else None)
            net.load_state_dict(ck[name+'_state_dict'],strict=True)
            net.requires_grad_(False)
            return net.eval().to(dev)
        a,c=create('actor'),create('critic')
        s=ck['actor_state_dict']['distribution.std_param']
        assert s.shape==(8,) and (s>0).all()
        return a,c,s.to(dev)


def fixed(nets,ranker,model,obs,age,task):
    from fork_head import representation
    n=len(age)
    actor,critic,s=nets
    x=actor(obs,stochastic_output=False)
    value=critic(obs).flatten()
    assert x.shape==(n,8) and value.shape==(n,)
    cloud=obs['perception'].reshape(n,768,3)[:,::16].flatten(1)
    raw=obs['policy']
    risk=representation(ranker,torch.cat((raw,cloud),1),value,age)[:,256:258]
    b=coefficients(model,raw,x,value,risk,age,task)
    return x,s,value,risk,b[:,:8]


def feedback(tag,mu,sd,x,s,b):
    """Return a bounded noise-space vector, plus pre-action diagnostics."""
    ray,g=constants(tag)
    assert mu.shape==sd.shape==x.shape==b.shape and mu.shape[1]==8 and s.shape==(8,)
    torch._assert_async(((sd>0)&(s>0)).all(),'nonpositive scale')
    d=(mu.double()-x.double())/s.double()
    u,limited=direction(b)
    l2=u.square().sum(1)
    length=l2.sqrt()
    axis=u/torch.where(length>0.,length,1.)[:,None]
    t=(axis*d).sum(1)
    along=t[:,None]*axis
    gap=(g*u-(along if ray else d))
    z=gap*(sd.double()/s.double())
    norm=z.square().sum(1).sqrt()
    factor=.25/norm.clamp_min(.25)
    v=factor[:,None]*z
    diag=torch.stack((d.square().sum(1),t.square(),(d-along).square().sum(1),gap.square().sum(1),
                      l2,(d*u).sum(1),t>g*length,l2>0,(t-g*length).square(),t>length,limited,
                      (v*(s.double()/sd.double())*gap).sum(1),z.square().sum(1),t,length),1)
    return v,norm>.25,u,diag


class Advice:
    def __init__(self,tag,n,ticks,device):
        assert tag in ARMS and ticks%32==0 and ticks>=32
        self.tag=tag
        self.n=n
        self.ticks=ticks
        self.device=torch.device(device)
        self.nets=networks(Path(os.environ['NIST_AIM_INITIAL']),device)
        self.log=torch.zeros((ticks//32,len(FIELDS)),device=device,dtype=torch.double)
        self.extra=torch.zeros((32,n),device=device)
        self.sq=torch.zeros((32,n),device=device,dtype=torch.double)
        self.cut=torch.zeros((32,n),device=device,dtype=torch.bool)
        self.info=torch.zeros((32,len(MEASURES)),device=device,dtype=torch.double)
        self.steps=self.blocks=0
        self.items=[]
        self.examples=[]
        self.collect={0,1,15,ticks//32-1,1999,2000}

    @torch.no_grad()
    def observe(self,tick,ranker,obs,mu,sd,age,task,eps):
        assert self.steps==tick and self.blocks==tick//32
        self.steps+=1
        x,s,value,risk,b=fixed(self.nets,ranker.params['model'],ranker.sense,obs,age,task)
        v,cut,u,diag=feedback(self.tag,mu,sd,x,s,b)
        k=tick%32
        h=(v*eps.double()).sum(1)
        self.extra[k].copy_(h)
        self.sq[k]=v.square().sum(1)
        self.cut[k]=cut
        self.info[k]=diag.sum(0)
        if self.blocks in self.collect:
            z=dict(tick=tick,eps=eps[:128],b=b[:128],v=v[:128],u=u[:128],h=h[:128],task=task[:128],
                   age=age[:128],value=value[:128],x=x[:128],mu=mu[:128],sd=sd[:128],
                   policy=obs['policy'][:128],hazard=risk[:128],diag=diag[:128])
            if k==0:
                z['perception']=obs['perception'][:128]
            self.items.append({key:a.clone() if torch.is_tensor(a) else a for key,a in z.items()})

    def apply(self,adv):
        assert self.steps==32*(self.blocks+1) and adv.shape==(32,self.n,1)
        a=adv[:,:,0]
        keep=self.blocks in self.collect
        if keep:
            check=dict(index=self.blocks,before=a[:,:128].clone(),items=self.items)
        h=self.extra
        torch._assert_async((torch.isfinite(h)&(self.sq<=.0625+1.e-12)).all(),'unbounded feedback')
        x=a.double()
        y=h.double()
        status=torch.stack([x.new_tensor(x.numel()),(y>0).sum(),(y<0).sum(),
             self.cut.sum(),self.sq.sum(),y.sum(),y.square().sum(),(x*y).sum(),x.square().sum(),
             (x*(x+y)<0).sum()])
        self.log[self.blocks]=torch.cat((status,self.info.sum(0)))
        a.add_(h)
        torch._assert_async(torch.isfinite(a).all(),'nonfinite feedback')
        if keep:
            check['after']=a[:,:128].clone()
            self.examples.append(check)
            self.items=[]
        self.blocks+=1

    def export(self):
        assert self.steps==self.ticks==32*self.blocks and not self.items
        def cpu(x):
            if isinstance(x,dict):
                return {k:cpu(y) for k,y in x.items()}
            if isinstance(x,list):
                return [cpu(y) for y in x]
            return x.cpu() if torch.is_tensor(x) else x
        return cpu(dict(bundle=BUNDLE,scale=SCALE,tag=self.tag,active=True,fields=FIELDS,base=BASE,
                        rows=self.log,sd=self.nets[2],examples=self.examples))
