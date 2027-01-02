"""Exercise the production Gaussian implementation, branch choices, audit and threshold lock on CPU."""
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from rsl_rl.modules.distribution import GaussianDistribution

from bridge_rules import (OFILE,RFILE,ORIGINAL,RISK,DEV,TEST,VALID,source,
                          location,table,digest,authorize)
from high_router import select,apply,act,load,Risk
from bridge_read import switches,draw
from bridge_gate import choose,levels
from noise_route import build


class Actor(nn.Module):
    is_recurrent=False

    def __init__(self,v):
        super().__init__()
        self.distribution=GaussianDistribution(output_dim=8,init_std=v)
        self.v=v
        apply(self.distribution)
        self.eval()

    def forward(self,x,stochastic_output=False):
        mu=x+self.v
        if stochastic_output:
            self.distribution.update(mu)
            return self.distribution.sample()
        return mu


def reject(fn,*args):
    try:
        fn(*args)
    except (AssertionError,FileNotFoundError,KeyError):
        return
    raise AssertionError('unexpected admission')


def test():
    a,b=Actor(.7),Actor(1.2)
    x=torch.randn(73,8)
    p=torch.linspace(0.,1.,73)
    for t in (1.,.5,.02,-1.):
        mask=select(p,t,'step')
        assert torch.equal(mask,p>t)
        saved=torch.get_rng_state()
        got=act(a,b,x,mask,True)
        state=torch.get_rng_state()
        torch.set_rng_state(saved)
        std=torch.where(mask[:,None],b.distribution.std_param,a.distribution.std_param)*.4
        mean=torch.where(mask[:,None],x+b.v,x+a.v)
        assert torch.equal(got,torch.normal(mean,std)) and torch.equal(state,torch.get_rng_state())
        assert torch.equal(state,torch.get_rng_state())
    f=np.array([.2,.5,.7,.1,.9,.9,.05],dtype='f')
    ok=f>.5
    lens=np.array([4,2,1])
    _,s=switches(f,ok,lens,'step',.5)
    assert s['switches'].tolist()==[2,0,0] and s['new'].tolist()==[1,2,0]
    reject(switches,f,~ok,lens,'step',.5)
    cut=levels(np.linspace(0,1,10000,dtype='f'))
    rows=[dict(level=v,success=40,new=2,actions=7) for v in cut['levels']+[-1.,1.]]
    rows[7]['new']=0
    assert choose(rows)==(0,7)
    rows[4]['success']=41
    assert choose(rows)==(4,4)
    rows[6]['success']=42
    assert choose(rows)==(4,6)


def inspect(root,pin):
    build(pin/'evaluate.py')
    assert digest(root/RFILE)==RISK and digest(root/OFILE)==ORIGINAL
    assert source(root,'base')['sha']==ORIGINAL
    net=Risk(3)
    bundle=load(root/RFILE)
    net.load_state_dict(bundle['model'],strict=True)
    assert bundle['summary']['at']==128000
    assert bundle['summary']['current']=='ff85c1f28bf0540ecd2edd5e029c2a8c9386c1f1b2cddd96fdc08c326a7ccce9'
    assert not set(VALID)&set(TEST)
    for seed in (*VALID,*TEST):
        b=load(table(root/'training',seed))
        for i in range(8):
            idx=draw(b['cells'].long(),seed+i,5,512)
            assert (b['cells'][idx]%5==torch.arange(5).repeat_interleave(512)).all()
        _,t,s=authorize(root,'base','old',seed,'j2')
        assert t==1. and s['new']==ORIGINAL
    for args in (('base','new',DEV[0]),('pair115','p0',TEST[0]),
                 ('pair115','high',DEV[0]),('pair115','old',TEST[0]),('base','old',0)):
        reject(location,root,*args,'j2')
    print('BRIDGE_CPU_OK',len(VALID),len(TEST),b['info']['tasks'],flush=True)


if __name__=='__main__':
    test()
    inspect(Path(sys.argv[1]),Path(sys.argv[2]))
