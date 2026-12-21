"""Regression runs on CPU without opening a simulation catalog."""
from pathlib import Path
from tempfile import TemporaryDirectory
import copy

import torch

from warm_data import Replay
from warm_model import KNOTS,basis,combine,network,validate,inputs
from warm_fit import fit,halves,predict,metric,train_half
from warm_score import gate


def fixture():
    from isaaclab_tasks.contrib.nist.config.agents.models import SimBaNetwork
    a=SimBaNetwork(278,1,hidden_dim=256,activation='swish')
    base={'mlp.'+key:v for key,v in a.state_dict().items()}
    base['obs_normalizer.count']=torch.tensor(7)
    base['encoders.perception.test']=torch.randn(3,4)
    return base


def test():
    torch.manual_seed(8044)
    b=fixture()
    order=halves(507,2)
    assert torch.equal(torch.cat(order).sort().values,torch.arange(507))
    assert torch.equal(order[0],halves(507,2)[0]) and not torch.equal(order[0],halves(507,3)[0])
    age=torch.arange(350)
    v=basis(age)
    assert v.shape==(350,len(KNOTS)) and v[0].count_nonzero()==0 and (v.diff(dim=0)>=0).all()
    assert torch.equal(v[128,:1],4*torch.tensor([128.])/350)
    assert v[128,1]==0 and 0<v[349,-1]<4
    x=torch.randn(350,278)
    rng=torch.get_rng_state()
    old=network(b,False,zero=False)
    clock=network(b,True,zero=False)
    assert torch.equal(torch.get_rng_state(),rng)
    torch.testing.assert_close(old(x),clock(inputs(x,age,True)),rtol=1.e-5,atol=1.e-5)
    assert (network(b,True)(inputs(x,age,True))==0).all()
    assert (network(b,False)(x)==0).all()
    for flag in (False,True):
        m=network(b,flag)
        state=combine(b,m,flag)
        assert torch.equal(state['obs_normalizer.count'],b['obs_normalizer.count'])
        bad=copy.deepcopy(state)
        bad['encoders.perception.test'][0,0]=0.
        try:
            validate(b,bad,flag)
        except AssertionError:
            pass
        else:
            raise AssertionError('changed encoder accepted')
    # A deterministic deployment fixture with mean-zero input. A deliberately
    # reversed dev label verifies that the best frozen snapshot is restored.
    lengths=torch.full((128,),2)
    target=(torch.arange(128)%2).bool()
    f=torch.repeat_interleave(target.float(),lengths)
    x=(2*f-1)[:,None].expand(256,278).clone()
    def replay(y):
        return Replay(x,torch.arange(256)%2,-y.float().repeat_interleave(2),lengths,
                      y,torch.arange(128),torch.arange(128)%5,[dict(index='fixture')])
    train,dev=replay(target),replay(~target)
    with TemporaryDirectory() as name:
        p=Path(name)
        a,s=fit(b,train,dev,True,p,limit=12)
        repeated,r=fit(b,train,dev,True,p,limit=12)
        assert a==repeated and all(torch.equal(v,r[k]) for k,v in s.items())
        assert a['best']<len(a['trace']) and not a['gate']['passed']
        out=predict(network(s,True,zero=False),dev,True)
        assert a['report']==metric(out,dev,train.prior())
        assert not gate(a['report'])['passed']
    print('WARM_FIT_OK')


if __name__=='__main__':
    test()
