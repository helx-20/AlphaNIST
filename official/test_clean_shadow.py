"""Run the pinned PPO update on a deterministic CPU fixture and check pre-clip gradients."""
from types import SimpleNamespace
from unittest.mock import patch
import copy
import torch
from torch import nn
from clean_shadow import snapshot,restore,step,steps
from clean_schedule import arrange


class Net(nn.Module):
    is_recurrent=False

    def __init__(self):
        super().__init__()
        self.k=nn.Parameter(torch.tensor(.25))
        self.register_buffer('mark',torch.tensor(0))

    def update_normalization(self,obs):
        self.mark.add_(1)

    def forward(self,x,**kwargs):
        self.y=self.k*x
        return self.y

    def get_output_log_prob(self,a):
        return -.5*(self.y-a).square()

    @property
    def output_entropy(self):
        return self.y*0.+1.

    @property
    def output_distribution_params(self):
        return self.y,torch.ones_like(self.y)

    @property
    def output_std(self):
        return torch.ones_like(self.y)

    def get_kl_divergence(self,a,b):
        return .5*(b[0]-a[0]).square()


class Batch(SimpleNamespace):
    hidden_states=(None,None)
    masks=None

    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.observations.batch_size=(self.observations.shape[0],)


class Storage(SimpleNamespace):
    Batch=Batch

    def clear(self):
        self.step=0

    def mini_batch_generator(self,*args):
        raise AssertionError('not installed')


def run():
    torch.manual_seed(514)
    x=torch.rand((32,8,1))+.3
    a=x*.25+.5
    st=Storage(step=32,observations=x,actions=a,values=.25*x,advantages=.2+x,
               returns=x,actions_log_prob=torch.full_like(a,-.125),distribution_params=(.25*x,x*0+1))
    actor,critic=Net(),Net()
    opt=torch.optim.Adam([actor.k,critic.k],lr=.00005)
    for p in (actor.k,critic.k):
        p.grad=torch.tensor(0.)
    opt.step()
    opt.zero_grad(set_to_none=True)
    alg=SimpleNamespace(is_multi_gpu=True,gpu_world_size=1,gpu_global_rank=0,storage=st,
        actor=actor,critic=critic,optimizer=opt,clip_param=.2,learning_rate=.00005,device='cpu',
        desired_kl=.01,schedule='adaptive',entropy_coef=.006,max_grad_norm=.001,value_loss_coef=1.,
        normalize_advantage_per_mini_batch=False,rnd=False,symmetry=False,use_mixed_precision=False,
        use_clipped_value_loss=True,num_mini_batches=4,num_learning_epochs=5,reduce_parameters=lambda:None)
    initial=copy.deepcopy(snapshot(alg))
    g=torch.randn((64,4,7),dtype=torch.float64)
    mass=.05+1.85*torch.rand(256,dtype=torch.float64)
    book,_=arrange(g@g.mT,mass,torch.randperm(256),156)
    with patch('torch.distributed.all_reduce',lambda *a,**k:None),patch('torch.distributed.broadcast',lambda *a,**k:None):
        for key,(ids,w) in book.items():
            restore(alg,initial)
            assert st.step==32 and alg.actor.mark==0 and steps(alg)==1
            grad,rates=step(alg,ids,w)
            sel=ids[0]
            truth=(-.5*x.flatten()[sel]*st.advantages.flatten()[sel]*w[sel]).mean()
            torch.testing.assert_close(grad[0],truth)
            assert grad.abs().max()>alg.max_grad_norm and alg.actor.mark==1
            assert len(rates)==20 and steps(alg)==21 and st.step==0 and alg.actor.k.item()!=.25
            assert 'mini_batch_generator' not in vars(st)
    restore(alg,initial)
    assert steps(alg)==1 and alg.actor.mark==0 and alg.actor.k.item()==.25
    print('SHADOW_PPO',len(book),20)


if __name__=='__main__':
    run()
