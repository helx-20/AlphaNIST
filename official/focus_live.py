"""Pre-draw scoring and linear Gaussian action advice from a single frozen predictor."""
import os
from pathlib import Path
import torch
from sense_actor import head,coefficients,BUNDLE,SCALE

ARMS={'focusbase':(False,False),'focuspair':(False,True),
      'focusmean':(False,False),'riskmean':(False,False)}
LINEAR=('focusmean','riskmean')
FIELDS=('n','positive','negative','limited','u2','h','h2','ah','a2','sign_change')


def ranking(tag):
    assert tag in ARMS
    return '1+p*(1-p)' if tag=='riskmean' else '1+1e6*sum(b^2)'


def read_model(device):
    return head(Path(os.environ['FORK_FILE']).with_name('Sensitivity88v1Sealed.pt'),device)


def ordered(tag,p,b):
    assert tag in ARMS and b.shape==(len(p),44)
    x=p.double()
    s=1.+1.e6*b.double().square().sum(1)
    y=1.+x*(1.-x) if tag=='riskmean' else s
    torch._assert_async((torch.isfinite(s)&(s>=1.)&(p>=0)&(p<=1)).all(),'invalid priority')
    return y,s


def score(tag,base,model,x,v,age,mu,task,p):
    from fork_head import representation
    z=representation(base,x,v,age)
    torch._assert_async((z[:,258]==p).all(),'invalid risk')
    b=coefficients(model,x[:,:150],mu,v,z[:,256:258],age,task)
    return ordered(tag,p,b)


def direction(b):
    u=b[:,:8].double()*128.
    norm=u.square().sum(1).sqrt()
    return u*(.25/norm.clamp_min(.25))[:,None],norm>.25


class Advice:
    def __init__(self,tag,n,ticks,device):
        self.tag=tag
        assert tag in ARMS and ticks%32==0 and ticks>=32
        self.n=n
        self.ticks=ticks
        self.device=torch.device(device)
        self.used=tag in LINEAR
        self.log=torch.zeros((ticks//32,len(FIELDS)),device=device,dtype=torch.double)
        self.extra=torch.zeros((32,n),device=device)
        self.sq=torch.zeros((32,n),device=device,dtype=torch.double)
        self.cut=torch.zeros((32,n),device=device,dtype=torch.bool)
        self.steps=self.blocks=0
        self.items=[]
        self.examples=[]
        self.collect={0,1,15,ticks//32-1,1999,2000}

    @torch.no_grad()
    def observe(self,tick,ranker,obs,mu,value,age,task,eps):
        from fork_head import representation
        assert self.steps==tick and self.blocks==tick//32
        self.steps+=1
        if not self.used:
            return
        cloud=obs['perception'].reshape(self.n,768,3)[:,::16].flatten(1)
        raw=obs['policy']
        feat=torch.cat((raw,cloud),1)
        prob=representation(ranker.params['model'],feat,value,age)[:,256:258]
        b=coefficients(ranker.sense,raw,mu,value,prob,age,task)
        u,cap=direction(b)
        k=tick%32
        h=(u*eps.double()).sum(1)
        self.extra[k].copy_(h)
        self.sq[k]=u.square().sum(1)
        self.cut[k]=cap
        if self.blocks in self.collect:
            z=dict(tick=tick,eps=eps[:128],b=b[:128,:8],u=u[:128],h=h[:128],task=task[:128],
                   age=age[:128],value=value[:128],mu=mu[:128],policy=raw[:128],hazard=prob[:128])
            self.items.append({k:t.clone() if torch.is_tensor(t) else t for k,t in z.items()})

    def apply(self,adv):
        assert self.steps==32*(self.blocks+1) and adv.shape==(32,self.n,1)
        a=adv[:,:,0]
        keep=self.blocks in self.collect
        if keep:
            check=dict(index=self.blocks,before=a[:,:128].clone(),items=self.items)
        if self.used:
            h=self.extra
            torch._assert_async((torch.isfinite(h)&(self.sq<=.0625+1.e-12)).all(),'unbounded direction')
            x=a.double()
            y=h.double()
            self.log[self.blocks]=torch.stack([x.new_tensor(x.numel()),(y>0).sum(),(y<0).sum(),
                self.cut.sum(),self.sq.sum(),y.sum(),y.square().sum(),(x*y).sum(),x.square().sum(),
                (x*(x+y)<0).sum()])
            a.add_(h)
            torch._assert_async(torch.isfinite(a).all(),'non-finite advice')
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
        return cpu(dict(bundle=BUNDLE,scale=SCALE,tag=self.tag,active=self.used,fields=FIELDS,
                        rows=self.log,examples=self.examples))
