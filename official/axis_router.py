"""Counterfactual swaps of fourth and remaining scales, without changing either checkpoint."""
from pathlib import Path
import torch
import numpy as np
import bridge_rules as base
from bridge_rules import (DEV,CONFIRM,TEST,STAGE,ORIGINAL,OFILE,RISK,RFILE,RATES,EVAL,
                          source,table,digest,write)
from high_router import Router as Parent

PARENT='a006e96f57873ed1c60562b60ed378e8dc30cc6d7eacb476d59c019e6c9f6db3'
ARMS=('fnhb','fnhd','fnhz')
CODES=('four','other','mfour','mother')
CARDS=('j2','j3','j0','j1','j2')


def location(root,name,code,seed,card):
    assert seed in TEST and card==CARDS[TEST.index(seed)]
    assert name[:4] in ARMS and (name[4:]=='114' or name[4:]=='120' and name[3]!='z')
    assert code in CODES
    return root/STAGE/name/code/(str(seed)+card)


def authorize(root,name,code,seed,card):
    out=location(root,name,code,seed,card)
    assert digest(Path(base.__file__).with_name('list.sha'))==PARENT
    _,level,spec=base.authorize(root,name,'new',seed,card)
    assert level==-1 and spec['old']==ORIGINAL and spec['factor']==.4
    spec.update(code=code,parent=PARENT,version='axis144a',
                mean_from=spec['new' if code.startswith('m') else 'old'],
                fourth_from=spec['new' if code.endswith('four') else 'old'],
                other_from=spec['new' if code.endswith('other') else 'old'])
    return out,-1. if code.startswith('m') else 1.,spec


def rearrange(scales,code):
    assert code in CODES and len(scales)==2 and all(len(d)==8 for d in scales)
    def src(i,j):
        return int(i==0) if ((j==3)==(code in ('four','mother'))) else i
    return [[scales[src(i,j)][j] for j in range(8)] for i in range(2)]


@torch.no_grad()
def cross(old,new,code):
    key='distribution.std_param'
    xy=[a.distribution for a in (old,new)]
    x,y=[s.std_param for s in xy]
    assert x.shape==y.shape==(8,) and x.dtype==y.dtype and x.data_ptr()!=y.data_ptr()
    assert tuple(xy[0].std_range)==tuple(xy[1].std_range)==(1.e-6,1.e6)
    before=[{k:t.detach().clone() for k,t in a.state_dict().items()} for a in (old,new)]
    assert set(before[0])==set(before[1]) and key in before[0]
    target=rearrange([s[key].tolist() for s in before],code)
    for i,t in enumerate([x,y]):
        t.copy_(t.new_tensor(target[i]))
    for i,a in enumerate((old,new)):
        for k,t in a.state_dict().items():
            if k==key:
                assert t.tolist()==target[i]
            else:
                assert torch.equal(t,before[i][k])
    return [(dist.std_param.detach().clamp(*dist.std_range)*.4).cpu().tolist() for dist in xy]


class Router(Parent):
    def __init__(self,*args,code,**kw):
        super().__init__(*args,**kw)
        assert self.level in (-1.,1.) and self.mode=='step'
        assert (self.level<0)==code.startswith("m")
        after=cross(self.old,self.new,code)
        assert after==rearrange(self.scales,code)
        self.scales=after


def align(ref,mixed,code):
    a,x=ref
    b,y=mixed
    s,t=a['spec'],b['spec']
    assert s['implementation']==t['parent']==PARENT and t['code']==code in CODES
    assert t['implementation']==digest(Path(__file__).with_name('list.sha'))
    assert all(s[k]==t[k] for k in ('card','seed','bank','source','old','new','risk','factor','grid','lock'))
    assert a['initial']==b['initial'] and np.array_equal(x['slots'],y['slots'])
    assert rearrange(a['scales'],code)==b['scales'] and s['code']=='new'
    assert b['new']==(b['actions'] if code.startswith('m') else 0) and b['switches']==0
    assert t['mean_from']==s['new' if code.startswith('m') else 'old']
    assert t['fourth_from']==s['new' if code.endswith('four') else 'old']
    assert t['other_from']==s['new' if code.endswith('other') else 'old']
