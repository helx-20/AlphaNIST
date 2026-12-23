"""Compare the deployed unit-weight PPO path with installed RSL-RL across updates.

Run two CPU workers with torch.distributed.run. Uses NIST checkpoint weights, Adam
state and actual archived observations. Rewards and terminations are constructed
test inputs. This is an implementation test, not a simulated learning curve.
"""
import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import torch
import torch.distributed as dist

from rsl_rl.algorithms import PPO
from rsl_rl.storage import RolloutStorage

from actor_audit import network, inputs
from five_banks import BASE
from joint_compare import verified
from light_report import checkpoint
from risk_draw import RiskDraw
from state_risk import digest, load
from weighted_ppo import update


def build(obs,state,n,rank,unit):
    from isaaclab_tasks.contrib.nist.config.agents.models import SimBaModel
    actor=network(obs).train()
    enc=dict(perception=dict(class_name='isaaclab_tasks.contrib.nist.config.agents.models:MLPEncoder',
                             output_dim=128,hidden_dims=[256],activation='elu',last_activation='elu'))
    value=SimBaModel(obs[:2],dict(critic=['policy','perception']),'critic',1,activation='swish',
                     obs_normalization=True,encoder_cfg=enc).train()
    st=RolloutStorage('rl',n,32,obs[:n],(8,))
    alg=PPO(actor,value,st,num_learning_epochs=5,num_mini_batches=4,clip_param=.2,
            gamma=.995,lam=.9,value_loss_coef=1.,entropy_coef=0.,learning_rate=1e-4,
            schedule='adaptive',desired_kl=.01,max_grad_norm=1.,use_clipped_value_loss=True,
            multi_gpu_cfg={'world_size':2,'global_rank':rank})
    assert alg.load(copy.deepcopy(state),None,True)
    alg.actor.train()
    alg.critic.train()
    assert alg.learning_rate==state['optimizer_state_dict']['param_groups'][0]['lr']
    assert len(alg.optimizer.state)==45
    if unit:
        alg.draw=RiskDraw(st,910068+rank,loss=True)
        st.mini_batch_generator=alg.draw.batches
    alg.rates=[]
    def observe(opt,args,kwargs):
        alg.rates.append(opt.param_groups[0]['lr'])
    alg.optimizer.register_step_post_hook(observe)
    return alg


def eq(x,y):
    torch.testing.assert_close(x,y,rtol=0,atol=0)


def exact(a,b):
    for field in ('actor','critic','optimizer'):
        eq(getattr(a,field).state_dict(),getattr(b,field).state_dict())
    assert a.learning_rate==b.learning_rate and a.rates==b.rates
    assert a.storage.step==b.storage.step==0


@torch.inference_mode()
def collect(alg,obs,indices,rewards,done,timeout):
    st=alg.storage
    n=indices.shape[1]
    ids=torch.arange(n)
    for j in range(32):
        x=obs[indices[j]]
        alg.act(x)
        v=alg.transition.values.squeeze(-1).clone()
        d=done[j]
        r=rewards[j]
        alg.process_env_step(obs[indices[j+1]],r,d,{'time_outs':timeout[j]})
        eq(st.rewards[j,:,0],r+.995*v*timeout[j].float())
        if hasattr(alg,'draw'):
            alg.draw.record(ids%5,torch.ones_like(r),d & (r<.5))
    last=obs[indices[-1]]
    alg.compute_returns(last)
    delta=torch.zeros(n)
    follow=alg.critic(last).flatten()
    for j in reversed(range(32)):
        allowed=(~done[j]).float()
        v=st.values[j,:,0]
        td=st.rewards[j,:,0]+allowed*.995*follow-v
        delta=td+allowed*.995*.9*delta
        eq(delta+v,st.returns[j,:,0])
        follow=v
    return tuple(st.distribution_params)


def together(net):
    h=hashlib.sha256()
    for model in (net.actor,net.critic):
        for k,t in model.state_dict().items():
            h.update(k.encode())
            h.update(t.detach().contiguous().cpu().numpy().tobytes())
    record=h.hexdigest()
    hashes=[None,None]
    dist.all_gather_object(hashes,record)
    assert hashes==[record,record]
    return record


def exercise(root,at,n,reps):
    rank=dist.get_rank()
    assert dist.get_world_size()==2 and 0<n<=4096 and 1<=reps<=50
    torch.manual_seed(560900+rank)
    obs,_,sources=inputs(root,BASE)
    model=verified(Path('ExtendOrdinaryS68U5000.log'),at,offset=1000)
    cfg=checkpoint(model,at-53000,0.)
    state=load(model)
    first=build(obs,state,n,rank,False)
    second=build(obs,state,n,rank,True)
    exact(first,second)
    init=together(first)
    g=torch.Generator().manual_seed(551000+rank)
    history=[]
    for i in range(reps):
        indices=torch.randint(len(obs),(33,n),generator=g)
        # Include success, safety, truncation, simultaneous flags and open tails.
        t=torch.randint(90,(32,n),generator=g)
        t[0,0],t[31,0],t[15,0],t[16,0]=0,1,2,3
        done=t<4
        timeout=(t==0)|(t==3)
        rewards=(t==1).float()+(t==3).float()-.002*torch.rand(32,n,generator=g)
        seed=torch.get_rng_state()
        inputs_for_step=(obs,indices,rewards,done,timeout)
        p=collect(first,*inputs_for_step)
        rng_a=torch.get_rng_state()
        torch.set_rng_state(seed)
        q=collect(second,*inputs_for_step)
        eq(rng_a,torch.get_rng_state())
        eq(p,q)
        for key in ('returns','advantages','actions','values','rewards','dones','actions_log_prob'):
            eq(getattr(first.storage,key),getattr(second.storage,key))
        loss_a=first.update()
        final=torch.get_rng_state()
        torch.set_rng_state(rng_a)
        loss_b=update(second)
        second.draw.finish_update(32*(i+1),True,False)
        eq(loss_a,loss_b)
        eq(final,torch.get_rng_state())
        exact(first,second)
        assert len(first.rates)==20*(i+1)
        for net in (first.actor,first.critic):
            assert int(net.obs_normalizer.count)==cfg['observations']+2*n*32*(i+1)
        step=cfg['optimizer_steps']+20*(i+1)
        assert all(int(v['step'])==step for v in first.optimizer.state.values())
        std=first.actor.state_dict()['distribution.std_param']
        assert torch.isfinite(std).all() and (std>0).all()
        history.append(dict(update=i+1,adam_step=step,lr=first.rates[-20:],
                            sha=together(first),std=std.tolist()))
    assert history[-1]['sha']!=init
    return dict(checkpoint=cfg['sha'],at=at,workers=2,lanes_per_worker=n,steps=32,epochs=5,minibatches=4,
                sources=sources,initial=init,updates=history,
                files={f.__name__:digest(Path(inspect.getfile(f))) for f in (PPO,RolloutStorage,RiskDraw,update)},
                torch=str(torch.__version__))


if __name__=='__main__':
    root,dest,at,n,reps=sys.argv[1:]
    assert not Path(dest).exists()
    dist.init_process_group('gloo')
    try:
        rec=exercise(Path(root),int(at),int(n),int(reps))
        if dist.get_rank()==0:
            with Path(dest).open('x') as file:
                json.dump(rec,file,allow_nan=False,indent=2)
                file.write('\n')
            print('PPO_PATH_OK',at,n,reps,digest(Path(dest)))
        dist.barrier()
    finally:
        dist.destroy_process_group()
