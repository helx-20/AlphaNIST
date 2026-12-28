"""Verify resetting, treatment order, rollout weights and zero-update gradients."""
from types import SimpleNamespace
from pathlib import Path
from itertools import permutations
import torch
from dense_meter import schedule,order,ARMS,OBSERVE,actor_terms
from dense_meter_entry import build


def test_symmetry():
    indices=list(schedule('formal'))
    assert not set(indices).intersection(schedule('pilot'))
    assert len(indices)==96 and OBSERVE==(0,352)
    assert {m:sum(order(i)==m for i in indices) for m in permutations(ARMS)}=={
           m:16 for m in permutations(ARMS)}
    assert len({97000000+i*20+j+r for i in indices for r in (0,1) for j in (0,2)})==96*4


class Tiny:
    def __init__(self,x):
        self.theta=x

    def __call__(self,obs,**kwargs):
        self.output_entropy=self.theta[1]*torch.ones(len(obs))
        self.v=obs*self.theta[0]

    def get_output_log_prob(self,a):
        return -0.5*(a-self.v).square()


def test_terms():
    x=torch.tensor([1.,.3],requires_grad=True)
    alg=SimpleNamespace(actor=Tiny(x),critic=lambda o,**k:o[:,None],entropy_coef=.006,clip_param=.2)
    o=torch.tensor([1.,-.2,2.])
    b=SimpleNamespace(observations=o,masks=None,hidden_states=(None,None),loss_weight=torch.tensor([2.,.1,.9]),
                      values=o[:,None],returns=o[:,None],actions=o+.5,advantages=torch.tensor([2.,1.,-1.]),
                      old_actions_log_prob=torch.full_like(o,-.125))
    loss,gap=actor_terms(alg,b)
    g,=torch.autograd.grad(loss,x)
    assert gap<1.e-6
    torch.testing.assert_close(g,torch.stack((-(b.loss_weight*.5*o*b.advantages).mean(),torch.tensor(-.006))))


if __name__=='__main__':
    test_symmetry()
    test_terms()
    code=build(Path('reachgrowplain84v1/train.py'))
    assert 'original' in code.co_names
    print('DENSE_METER_TEST_OK')
