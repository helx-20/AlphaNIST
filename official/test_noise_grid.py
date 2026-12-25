"""Check multiplier edits, mean hook, exact contrasts, and anti-leakage conditions."""
import numpy as np
import torch

from noise_grid import STD,identical,build,key,GRID,NAMES
from noise_grid_report import select,design,crossfit
from mean_only import use_mean


def test_actor():
    torch.manual_seed(117)
    state={STD:torch.rand(8)+.1,'x':torch.rand(8,17)}
    before={k:v.clone() for k,v in state.items()}
    for m in NAMES:
        for i in GRID[:-1]:
            p=build(key(m,i),state)
            c=p['actor_state_dict']
            assert p['diagnostic']['mean_only']==(i==0)
            assert identical(c['x'],state['x'])
            assert identical(c[STD],before[STD]*(i/5 if i else 1))
            c[STD].fill_(2)
            assert all(identical(v,before[k]) for k,v in state.items())
    class Actor(torch.nn.Module):
        def forward(self,x,stochastic_output):
            self.output_mean=2*x
            return self.output_mean+torch.randn_like(x)
    a=Actor()
    x=torch.ones((2560,8))
    snapshot=torch.get_rng_state()
    value=a(x,stochastic_output=True)
    after=torch.get_rng_state()
    torch.set_rng_state(snapshot)
    a.register_forward_hook(use_mean,with_kwargs=True)
    result=a(x,stochastic_output=True)
    assert not identical(value,result) and identical(result,2*x)
    assert identical(after,torch.get_rng_state())


def test_select():
    y=np.full((6,5),20100,dtype=np.int32)
    r=select(y)
    assert r['chosen']==0 and r['selected']==[0]*5
    y[3,4]+=1
    assert select(y)['selected']==[3,3,3,3,0]
    x=np.zeros((6,5),dtype='uint16')
    for i in range(5):
        x[i,i]=20480
    r=select(x)
    assert r['selected']==[1,0,0,0,0] and r['combined']==0
    rng=np.random.default_rng(43220)
    for _ in range(250):
        y=rng.integers(20000,20481,(6,5))
        r=select(y)
        for i in range(5):
            z=y.copy()
            z[:,i]=rng.integers(0,20481,6)
            assert select(z)['selected'][i]==r['selected'][i]
    data={}
    for m in NAMES:
        for i in GRID:
            x=rng.random((5,5,4096))
            clean=x<(.95+i*.004 if m=='r' else .95-i*.004)
            data[key(m,i)]=dict(clean=clean,safety=x>.99,timeout=~clean&(x<=.99),by100=x<.8)
    out=crossfit(data)
    assert out['groups']['r']['chosen']==5 and out['groups']['o']['chosen']==0
    assert sum(out['by_task'])==sum(out['by_bank'])==out['net']
    d=design(GRID)
    assert len(d)==36 and len({tuple(sorted(p)) for p in d.values()})==36
    assert d['o0_1']=={'g78o0':1,'g78o1':-1}
    assert d['r_o5']=={'s84plain84':1,'a85ppo84':-1}
    assert d['r3_5']=={'g78r3':1,'s84plain84':-1}


if __name__=='__main__':
    test_actor()
    test_select()
    print('NOISE_GRID_OK')
