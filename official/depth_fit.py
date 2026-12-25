"""Train separate fork scorers. No changes to the actor or reset-risk weights."""
from pathlib import Path
import json
import sys

import torch
from torch import nn
from torch.nn import functional as F

from depth_data import restore, sha
from refit_fit import signature, deliver
from fork_head import predict_xy

SEED = 76251225
KINDS = ('residual','adapt')


class Scorer(nn.Module):
    def __init__(self, net, params, kind):
        super().__init__()
        assert kind in KINDS
        self.adapt = kind=='adapt'
        self.hidden = nn.Sequential(nn.Linear(267,64),nn.SiLU(),nn.Linear(64,2))
        nn.init.zeros_(self.hidden[-1].weight)
        nn.init.zeros_(self.hidden[-1].bias)
        self.trunk = nn.Linear(256,256)
        with torch.no_grad():
            self.trunk.weight.copy_(net['layers.2.weight'])
            self.trunk.bias.copy_(net['layers.2.bias'])
        self.trunk.requires_grad_(self.adapt)
        for k in ('weight','bias'):
            self.register_buffer('risk_'+k, net['layers.4.'+k].detach().clone())
        for k in ('coef','mu','sd','scale'):
            self.register_buffer(k,params[k].float())

    def features(self,u,x):
        if not self.adapt:
            return u.float()
        h = self.trunk(x).relu()
        p = F.linear(h,self.risk_weight,self.risk_bias).softmax(1)
        r = torch.cat([p[:,1:],p[:,1:].sum(1,keepdim=True)],1).clamp(0.,1.)
        return torch.cat([h,r,r.clamp_min(1.e-7).log(),u[:,-5:].float()],1)

    def forward(self,u,x):
        q = ((self.features(u,x)-self.mu)/self.sd).clamp(-5.,5.)
        return q@self.coef[1:]+self.coef[0]+self.hidden(q)

    def costs(self,u,x,y):
        s = self(u,x)
        return (s.exp()-(y/self.scale.double()).float()*s).mean(0)

    @torch.no_grad()
    def predict(self,u,x):
        y=self(u,x).clamp(-6.,6.).double().exp()*self.scale.double()
        y[:,1].clamp_(1.,350.)
        assert torch.isfinite(y).all() and (y>0.).all()
        return y


def initialize(net,params,kind):
    torch.manual_seed(SEED)
    return Scorer(net,params,kind)


@torch.no_grad()
def assess(model,u,x,y):
    sums=torch.zeros(2,dtype=torch.double)
    for i in range(0,len(y),4096):
        j=slice(i,i+4096)
        sums+=model.costs(u[j],x[j],y[j]).double()*len(y[j])
    out=sums/len(y)
    assert torch.isfinite(out).all()
    return out.tolist()


def select(log):
    return min(range(len(log)), key=lambda i: sum(log[i]['validation']))


def train(net,params,kind,u,x,y,epochs,validation=None):
    model=initialize(net,params,kind)
    groups=[dict(params=model.hidden.parameters(),lr=.001)]
    if model.adapt:
        groups.append(dict(params=model.trunk.parameters(),lr=.00001))
    optimizer=torch.optim.AdamW(groups,weight_decay=.01)
    g=torch.Generator().manual_seed(SEED)
    history=[]
    with torch.no_grad():
        ref=predict_xy(params,u)
        pred=model.predict(u,x)
        init=(pred/ref-1.).abs().amax(0)
        assert torch.isfinite(init).all() and (init<2.e-3).all(),init
    start=stamp(model)
    for epoch in range(epochs+1):
        if epoch>0:
            for idx in torch.randperm(len(y),generator=g).split(1024):
                optimizer.zero_grad(set_to_none=True)
                loss=model.costs(u[idx],x[idx],y[idx]).sum()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
        row=dict(epoch=epoch,train=assess(model,u,x,y))
        if validation is not None:
            row['validation']=assess(model,*validation)
        history.append(row)
    return model,dict(initial=init.tolist(),start=start,curve=history,final=stamp(model))


def stamp(model):
    return signature({k:v.detach() for k,v in model.named_parameters() if k.startswith('hidden.') or k.startswith('trunk.')})

def choose(net, kind, u, x, y, stop, epochs=20):
    from fork_head import fit_xy
    # All standardization, scale and ridge estimates come from inner training only.
    iu,ix,iy=u[~stop],x[~stop],y[~stop]
    params=fit_xy(iu,iy)
    _,log=train(net,params,kind,iu,ix,iy,epochs,(u[stop],x[stop],y[stop]))
    log.update(linear=signature(params),selected=select(log['curve']))
    return log


def reload_models(path,net,params,meta):
    pack=torch.load(path,weights_only=True,map_location='cpu')
    assert pack['meta']==meta and pack['seed']==SEED and pack['base']==signature(params)
    models=[]
    for kind in KINDS:
        m=initialize(net,params,kind)
        assert pack['run'][kind]['final']['start']==stamp(m)
        changed=pack['state'][kind]
        allowed={k for k,p in m.named_parameters() if p.requires_grad}
        assert set(changed)==allowed
        miss,extra=m.load_state_dict(changed,strict=False)
        assert not extra and set(miss)==set(m.state_dict())-allowed
        assert pack['run'][kind]['final']['final']==stamp(m)
        models.append(m.eval())
    return models


def run(cache,base,target):
    net,u,y,x,stop,params,meta=restore(cache)
    data={}
    states={}
    for kind in KINDS:
        log=choose(net,kind,u,x,y,stop)
        n=log['selected']
        print(kind,'train',log['linear'],'chosen',n,log['curve'][n],flush=True)
        m,final=train(net,params,kind,u,x,y,n)
        states[kind]={k:p.detach() for k,p in m.named_parameters() if p.requires_grad}
        data[kind]=dict(tuning=log,final=final)
    for stage in ('tuning','final'):
        assert data['adapt'][stage]['start']==data['residual'][stage]['start']
    assert data['adapt']['tuning']['linear']==data['residual']['tuning']['linear']!=signature(params)
    pack=dict(meta=meta,seed=SEED,base=signature(params),run=data)
    if not base.exists():
        with base.open('xb') as f:
            torch.save(dict(**pack,state=states),f)
    for kind,m in zip(KINDS,reload_models(base,net,params,meta),strict=True):
        assert data[kind]['final']['final']==stamp(m)
    deliver(dict(**pack,weights=sha(base),cache=sha(cache)),target)


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    run(*map(Path,sys.argv[1:]))
