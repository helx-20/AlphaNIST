"""Exercise the actual PPO actor, storage, bootstrap, optimization and value probe."""
from copy import deepcopy
from tempfile import TemporaryDirectory
from pathlib import Path

import torch
from tensordict import TensorDict
from failure_only import initialize
from value_probe import ValueProbe,AGES
from warm_model import network,combine,inputs,ADJUST
from warm_policy import transplant,with_age,AGE


def make(n,obs,steps):
    from rsl_rl.algorithms import PPO
    from rsl_rl.storage import RolloutStorage
    from isaaclab_tasks.contrib.nist.config.agents.models import SimBaModel
    def make_model(role):
        enc=dict(perception=dict(class_name='isaaclab_tasks.contrib.nist.config.agents.models:MLPEncoder',
                                  output_dim=128,hidden_dims=[256],activation='elu',last_activation='elu'))
        act=role=='actor'
        dist=dict(class_name='GaussianDistribution',init_std=1.,std_type='scalar') if act else None
        return SimBaModel(obs,{role:['policy','perception']},role,8 if act else 1,activation='swish',
                          obs_normalization=True,encoder_cfg=enc,distribution_cfg=dist)
    alg=PPO(make_model('actor'),make_model('critic'),RolloutStorage('rl',n,steps,obs,[8]),
            gamma=1.,lam=.9,entropy_coef=.006,learning_rate=.0001,num_mini_batches=2,num_learning_epochs=1)
    return alg


def test(clock,adjust=False):
    n=8
    torch.manual_seed(828)
    obs=TensorDict(dict(policy=torch.randn(n,150),perception=torch.randn(n,2304)),batch_size=[n])
    alg=make(n,obs,4)
    for group in alg.optimizer.param_groups:
        for p in group['params']:
            p.grad=torch.zeros_like(p)
    alg.optimizer.step()
    alg.optimizer.zero_grad(set_to_none=True)
    start=deepcopy(dict(critic_state_dict=alg.critic.state_dict(),actor_state_dict=alg.actor.state_dict()))
    initialize(alg,66)
    critic=network(start['critic_state_dict'],clock,zero=False)
    if clock:
        with torch.no_grad():
            critic[0].weight[:,278:].normal_(0,.15)
    trained=combine(start['critic_state_dict'],critic,clock)
    if adjust:
        assert clock
        trained[ADJUST]=torch.linspace(-.01,.13,350)
    age=torch.tensor([0,32,64,256,319,348,349,0])
    rng=torch.get_rng_state()
    with torch.no_grad():
        action=alg.actor(obs,stochastic_output=True)
    torch.set_rng_state(rng)
    base_latent=alg.critic.get_latent
    transplant(alg,age,start,trained,clock)
    assert torch.equal(rng,torch.get_rng_state())
    assert all(t['step']==1 for t in alg.optimizer.state.values())
    expected=[]
    frame=[]
    with torch.inference_mode():
        for j in range(4):
            frame.append(age.clone())
            baseline=critic(inputs(base_latent(obs),age,clock))
            if adjust:
                baseline-=trained[ADJUST][age,None]
            a=alg.act(obs)
            if not j:
                torch.testing.assert_close(action,a,rtol=0,atol=0)
            done=age==349
            age.copy_(torch.where(done,0,age+1))
            alg.process_env_step(obs,-done.float(),done,{})
            torch.testing.assert_close(alg.storage.values[j],baseline)
            assert AGE not in obs
            expected.append(baseline)
        last=critic(inputs(base_latent(obs),age,clock))
        if adjust:
            last-=trained[ADJUST][age,None]
        alg.compute_returns(obs)
        rewards=alg.storage.rewards[-1]
        torch.testing.assert_close(alg.storage.returns[-1],rewards+last*(1.-alg.storage.dones[-1].float()))
        if clock:
            assert torch.equal(alg.storage.observations[AGE][:,:,0],torch.stack(frame))
            assert not torch.equal(expected[0],expected[1])
    before=alg.critic.mlp[0].weight.detach().clone()
    alg.update()
    if adjust:
        assert torch.equal(getattr(alg.critic,ADJUST),trained[ADJUST])
    assert all(t['step']==3 for p,t in alg.optimizer.state.items() if p in set(alg.actor.parameters()))
    assert all(alg.optimizer.state[p]['step']==2 for p in alg.critic.parameters())
    assert not torch.equal(alg.critic.mlp[0].weight,before)
    if clock:
        assert not torch.equal(alg.critic.mlp[0].weight[:,278:],before[:,278:])
    with TemporaryDirectory() as tmp,torch.inference_mode():
        path=Path(tmp)/'test.pt'
        torch.save(dict(critic_state_dict=alg.critic.state_dict()),path)
        p=ValueProbe()
        lengths=torch.tensor([349,34,89,375,37,300,257,320])
        lanes=torch.arange(n-1,-1,-1)
        want={}
        for t in AGES:
            p.record(t,obs,lengths*(lengths<=t))
            feed=with_age(obs,torch.full((n,),t)) if clock else obs
            want[str(t)]=alg.critic(feed)[:,0][lanes[lengths[lanes]>t]]
        out=p.finish(path,lanes,lengths)
        for key,v in want.items():
            torch.testing.assert_close(torch.tensor(out[key]),v,rtol=1e-5,atol=2e-6)
    print('WARM_POLICY_OK',clock,adjust)


if __name__=='__main__':
    test(False)
    test(True)
    test(True,True)
