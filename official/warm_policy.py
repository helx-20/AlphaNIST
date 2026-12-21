"""Release one independently checked value network into ordinary finite-horizon PPO."""
import json
from run_event import event
import os
from pathlib import Path

import torch
import torch.distributed as dist
from tensordict import TensorDict
from warm_fit import locked,gate
from warm_model import WIDTH,HORIZON,BASE,KNOTS,ADJUST,inputs,validate
from warm_replay import COUNTS,digest


AGE='critic_age'


def approved(private,sha):
    if (private/'fresh.json').exists():
        from warm_adjust import released
        return released(private,sha)
    path=private/'check.json'
    assert len(sha)==64 and digest(path)==sha
    result=json.loads(path.read_text())
    d,key,new=locked(private,result['development'])
    assert result['source']==BASE and result['selected']==key
    assert result['artifact']==d['candidates'][key]['artifact']
    assert result['report']['prior']==d['prior']
    assert result['gate']==gate(result['report']) and result['gate']['passed']
    info=result['sample']['stream']
    assert info['rank']==967 and info['k']==COUNTS[967] and info['source']==BASE
    assert info['solver']==0 and info['actor_frozen']
    assert info['horizon']==HORIZON and info['cap']==0.
    assert result['report']['ages']['0']['n']==COUNTS[967]
    assert len({v['stream']['signature'] for v in d['train']+d['development']+[result['sample']]})==4
    return result,new


def attach_clock(net,optimizer=None,*,adjust=False):
    """Use the same scalar action age at collection, bootstrap and minibatch time."""
    first=net.mlp[0]
    previous=first.weight
    assert first.in_features==WIDTH and previous.shape==(256,WIDTH)
    assert not net.is_recurrent and AGE not in net.obs_groups
    w=torch.nn.Parameter(torch.nn.functional.pad(previous.detach(),(0,len(KNOTS))))
    if optimizer is not None:
        assert previous not in optimizer.state
        group,i=[(g,i) for g in optimizer.param_groups for i,p in enumerate(g['params']) if p is previous][0]
        assert sum(p is previous for g in optimizer.param_groups for p in g['params'])==1
        group['params'][i]=w
    first.in_features=w.shape[1]
    first.weight=w
    get=net.get_latent
    def conditioned(obs,masks=None,hidden_state=None):
        assert masks is None and hidden_state is None
        return inputs(get(obs,masks,hidden_state),obs[AGE],True)
    net.get_latent=conditioned
    if adjust:
        net.register_buffer(ADJUST,w.new_zeros(HORIZON))
        forward=net.forward_with_features
        def calibrated(obs,masks=None,hidden_state=None,stochastic_output=False):
            v,features=forward(obs,masks,hidden_state,stochastic_output)
            assert v.shape==obs[AGE].shape and v.shape[-1]==1
            return v-getattr(net,ADJUST)[obs[AGE].long()],features
        net.forward_with_features=calibrated


def with_age(obs,age):
    """Separate copy of the clock. Simulator auto-reset can mutate the source in place."""
    assert AGE not in obs and obs.batch_size==age.shape
    torch._assert_async(((age>=0)&(age<HORIZON)).all(),'invalid pre-action age')
    return TensorDict({**dict(obs.items()),AGE:age.clone()[:,None]},batch_size=obs.batch_size,device=obs.device)


def wire(alg,age):
    storage=alg.storage.observations
    assert AGE not in storage and storage.batch_size[1:]==age.shape
    storage.set(AGE,age.new_zeros((*storage.batch_size,1)))
    act,finish=alg.act,alg.compute_returns
    def collect(obs):
        return act(with_age(obs,age))
    def returns(obs):
        return finish(with_age(obs,age))
    alg.act=collect
    alg.compute_returns=returns


@torch.no_grad()
def transplant(alg,age,start,new,clock):
    """Keep every actor parameter and its optimizer slots from the original checkpoint."""
    validate(start['critic_state_dict'],new,clock)
    actor,critic=alg.actor,alg.critic
    assert alg._raw_actor is actor and alg._raw_critic is critic
    assert not actor.is_recurrent and alg.rnd is None and AGE not in actor.obs_groups
    assert not set(critic.parameters()).intersection(alg.optimizer.state)
    assert set(alg.optimizer.state)==set(actor.parameters())
    assert not critic.mlp[-1].weight.count_nonzero() and not critic.mlp[-1].bias.count_nonzero()
    if clock:
        attach_clock(critic,alg.optimizer,adjust=ADJUST in new)
        wire(alg,age)
    critic.load_state_dict(new,strict=True)
    params=[p for g in alg.optimizer.param_groups for p in g['params']]
    assert len(set(params))==len(params) and set(params)==set(actor.parameters())|set(critic.parameters())
    for model,ref in [(actor,start['actor_state_dict']),(critic,new)]:
        state=model.state_dict()
        assert state.keys()==ref.keys() and all(torch.equal(v.cpu(),ref[k].cpu()) for k,v in state.items())


def entropy_for(folder):
    """Only the two isolated ablation directories permit a zero bonus."""
    name=Path(folder).name
    if name in ('warmCheck','warmControl'):
        return .006
    if name in ('warmZeroCheck','warmZeroControl'):
        return 0.
    raise ValueError('Unregistered value warm-up run')


def install(runner,factor,sha):
    env,alg=runner.env,runner.alg
    raw=env.unwrapped
    assert runner.is_distributed and dist.get_world_size()==2 and env.num_envs==4096
    assert runner.current_learning_iteration==53001 and raw.cfg.is_finite_horizon and not factor
    assert os.environ['NIST_REWARD']=='five-failure' and os.environ['NIST_RISK_MODE']=='control'
    assert env.max_episode_length==HORIZON and alg.storage.num_transitions_per_env==32
    assert not raw.episode_length_buf.any()
    target=raw.event_manager.get_term_cfg('reset_strategies').func.target_training
    assert target.mode=='control' and not target.combined and not target.draw.guided
    entropy=entropy_for(target.folder)
    assert (alg.gamma,alg.lam,alg.entropy_coef,alg.desired_kl)==(1.,.9,entropy,.01)
    if entropy==0.:
        event('WARM_ENTROPY',raw.cfg.seed,entropy,flush=True)
    base=Path(os.environ['NIST_CONTINUE'])
    assert digest(base)==BASE
    start=torch.load(base,map_location='cpu',weights_only=False)
    private=target.folder.parent/'valueReplay/fit'
    release,new=approved(private,sha)
    key=release['selected']
    hashes=[None,None]
    dist.all_gather_object(hashes,sha)
    assert hashes==[sha,sha]
    transplant(alg,raw.episode_length_buf,start,new,key=='clock')
    event('WARM_START',raw.cfg.seed,key,sha,release['artifact'],flush=True)
