"""Contract tests with native RSL Gaussian noise. No Isaac Lab or GPU required."""
from pathlib import Path

import numpy as np
import torch
from rsl_rl.modules.distribution import GaussianDistribution

from route_evidence import switches,totals
from route_policy import act,features,select
from route_run import build,key_for


class TestActor(torch.nn.Module):
    is_recurrent=False

    def __init__(self,mean,scale):
        super().__init__()
        self.offset=mean
        self.distribution=GaussianDistribution(8,init_std=scale,std_range=(.01,2.))
        self.eval()

    def forward(self,obs,stochastic_output=False):
        z=(obs-self.offset)*.625
        if not stochastic_output:
            return z
        self.distribution.update(z)
        return self.distribution.sample()


def reject(f):
    try:
        f()
    except (AssertionError,KeyError,ValueError):
        return
    raise AssertionError('invalid input accepted')


@torch.inference_mode()
def test():
    torch.manual_seed(312)
    obs=torch.randn(2560,8)
    a,b=TestActor(9.,.35),TestActor(-2.,3.)
    state=torch.get_rng_state()
    x=a(obs,stochastic_output=True)
    after=torch.get_rng_state()
    torch.set_rng_state(state)
    y=b(obs,stochastic_output=True)
    for mask in (torch.zeros(len(x),dtype=torch.bool),torch.ones(len(x),dtype=torch.bool),torch.arange(len(x))%3==0):
        torch.set_rng_state(state)
        z=act(a,b,obs,mask,True)
        assert torch.equal(z,torch.where(mask[:,None],y,x))
        assert torch.equal(torch.get_rng_state(),after)
    s=torch.tensor([.49,.5,.51,.9,.3])
    init=select(s,.5,'step')
    assert init.tolist()==[False,False,True,True,False]
    assert torch.equal(select(1.-s,.5,'start',init),init)
    assert not torch.equal(select(1.-s,.5,'step',init),init)
    assert select(s,-1.,'step').all() and not select(s,1.,'step').any()
    reject(lambda:select(s,float('nan'),'step'))
    reject(lambda:select(s,.5,'bad'))
    assert key_for(.5)!=key_for(.50000001)
    obs={'policy':torch.randn(12,150),'perception':torch.randn(12,2304)}
    q=features(obs)
    assert q.shape==(12,294) and torch.equal(q[:,150:],obs['perception'].view(12,768,3)[:,::16].flatten(1))
    score=np.array([.4,.5,.9,.1,.6,.3,.7,.9,.8,.2],dtype=np.float32)
    length=np.array([1,4,1,3,1])
    first,d=switches(score,score>.5,length,'step',.5)
    assert np.array_equal(first,score[[0,1,5,6,9]])
    assert d['switches'].tolist()==[0,3,0,0,0]
    assert d['to_old'].tolist()==[0,1,0,0,0]
    assert d['first_new'].tolist()==[0,2,0,1,0]
    assert d['first_old_return'].tolist()==[0,3,0,0,0]
    agg=totals(d)
    assert agg['actions']==10 and agg['always_new']==1 and agg['never_new']==3 and agg['new']==5
    fixed=np.repeat(first>.5,length)
    _,d=switches(score,fixed,length,'start',.5)
    assert totals(d)['switches']==0 and totals(d)['new']==3
    reject(lambda:switches(score,fixed,length,'step',.5))
    reject(lambda:switches(score,score>.5,length,'start',.5))
    reject(lambda:switches(score,score>=.5,length,'step',.5))
    reject(lambda:switches(score,np.ones(10,dtype=bool),length+1,'step',.5))
    build(Path(__file__).with_name('evaluate.py'))
    print('ROUTE_POLICY_OK 2560 lanes, one native draw, strict switch, episode boundaries')


if __name__=='__main__':
    test()
