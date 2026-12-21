"""Verify full-weight coverage and compare an entire CPU update to installed RSL-RL."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
from itertools import chain
import torch
from torch import nn
from tensordict import TensorDict
from rsl_rl.storage import RolloutStorage
from rsl_rl.algorithms import PPO
from risk_draw import RiskDraw
from risk_coverage import Coverage
from weighted_ppo import average,terms,update


class Linear(nn.Linear):
    is_recurrent=False

    def forward(self,obs,**kwargs):
        out=super().forward(obs['p'])
        self.output_std=out.sigmoid()+.3
        self.dist=torch.distributions.Normal(out,self.output_std)
        self.output_distribution_params=(out,self.output_std)
        self.output_entropy=self.dist.entropy().sum(-1)
        return out

    def get_output_log_prob(self,x):
        return self.dist.log_prob(x).sum(-1)

    def get_kl_divergence(self,old,new):
        return torch.distributions.kl_divergence(torch.distributions.Normal(*old),
                                                 torch.distributions.Normal(*new)).sum(-1)

    def update_normalization(self,obs):
        self.seen=obs['p'].sum().item()


def run(root,method):
    torch.manual_seed(347)
    n=64
    obs=TensorDict(dict(p=torch.zeros(n,5)),batch_size=[n])
    s=RolloutStorage('rl',n,32,obs,(2,))
    for x in [s.observations['p'],s.actions,s.values,s.advantages,s.returns,s.actions_log_prob]:
        x.normal_()
    s.distribution_params=(torch.randn_like(s.actions),torch.rand_like(s.actions)+.1)
    actor,critic=Linear(5,2),Linear(5,1)
    opt=torch.optim.Adam(chain(actor.parameters(),critic.parameters()),lr=.0005)
    alg=Obj(storage=s,actor=actor,critic=critic,optimizer=opt,learning_rate=.0005,device='cpu',
            rnd=None,symmetry=None,normalize_advantage_per_mini_batch=False,use_mixed_precision=False,
            desired_kl=.01,schedule='adaptive',is_multi_gpu=False,gpu_global_rank=0,
            num_mini_batches=4,num_learning_epochs=5,clip_param=.2,use_clipped_value_loss=True,
            entropy_coef=.006,value_loss_coef=1.,max_grad_norm=1.)
    if method!='stock':
        full=method!='draw'
        dest=root/(method+'.pt')
        cov=Coverage(s,dest,full)
        d=RiskDraw(s,66,coverage=cov,loss=full)
        s.mini_batch_generator=d.batches
        ids=torch.arange(n)
        slots=ids.clone()
        w=torch.ones(n)
        with torch.inference_mode():
            for j in range(32):
                if j==1 and method!='unit':
                    cov.copy(ids[:16],ids[16:32])
                    slots[16:32]=slots[:16]
                    w[:32]=.5
                    w[32:48]=2
                failed=(ids%4==0)&(j==31)
                cov.record(j+1,slots,failed,failed&(ids<32))
                d.record(ids%5,w,failed)
    outcome=PPO.update(alg) if method in ('stock','draw') else update(alg)
    if method!='stock':
        d.finish_update(32,False,False)
        cov.save(32)
        data=torch.load(dest,weights_only=True)
        raw,appear,unique,expect=d.trace[0].tolist()
        assert raw==16 and len(data['rows'])==raw
        if full:
            assert appear==80 and unique==expect==16
        if method!='unit':
            assert data['rows'][:,1].unique().numel()==12 and data['rows'][:,2].unique().numel()==12
    return (outcome,actor.state_dict(),critic.state_dict(),opt.state_dict(),actor.seen,critic.seen,
            torch.get_rng_state())


def analytic():
    raw=torch.tensor([.0625,.125,.25,.5,1.,2.])
    w=raw/raw.mean()
    ix=torch.arange(len(w)).repeat_interleave((raw*16).long())
    batch=Obj(advantages=torch.tensor([[1.],[-1.],[0.],[1.],[-1.],[.5]]),old_actions_log_prob=torch.zeros(6,1),
              returns=torch.ones(6,1),values=torch.zeros(6,1))
    ratio=torch.tensor([2.,2.,1.,.1,.1,1.15],requires_grad=True)
    v=torch.linspace(-1,2,6).view(-1,1).requires_grad_()
    e=torch.linspace(0,1,6).requires_grad_()
    losses=terms(Obj(clip_param=.2),batch,ratio.log(),v,e,w)
    adv=batch.advantages.flatten()[ix]
    policy=torch.maximum(-adv*ratio[ix],-adv*ratio[ix].clamp(.8,1.2))
    value=torch.maximum((v[ix]-1)**2,(v[ix].clamp(-.2,.2)-1)**2)
    exact=(policy.mean(),value.mean(),-e[ix].mean())
    torch.testing.assert_close(losses,exact)
    torch.testing.assert_close(torch.autograd.grad(sum(losses),(ratio,v,e)),
                               torch.autograd.grad(sum(exact),(ratio,v,e)))
    try:
        average(torch.ones(6,6),w)
    except ValueError:
        pass
    else:
        raise AssertionError('invalid broadcasting')
    # The reduction uses a common rollout denominator.
    assert torch.isclose((average(ratio[:3],w[:3])+average(ratio[3:],w[3:]))/2,average(ratio,w))


if __name__=='__main__':
    torch.set_num_threads(1)
    analytic()
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        stock=run(root,'stock')
        unit=run(root,'unit')
        torch.testing.assert_close(stock,unit,rtol=0,atol=0)
        full=run(root,'loss')
        draw=run(root,'draw')
        assert torch.equal(full[-1],draw[-1])
        x,y=[torch.load(root/(tag+'.pt'),weights_only=True) for tag in ('loss','draw')]
        assert torch.equal(x['rows'],y['rows']) and torch.equal(x['step_draws'],y['step_draws'])
        assert not torch.equal(full[1]['weight'],draw[1]['weight'])
    print('WEIGHTED_PPO_PASS')
