"""Evaluate the fixed 53k stochastic policy for value warm-up, with no PPO updates."""
import os
import sys
from pathlib import Path

import warp as wp
wp.config.enable_backward=False
import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner
from isaaclab_rl.entrypoints import run_train_cli

from device_cooling import replay_pause
from five import configure, TASKS
from fork_state import ForkState
from frozen_harvest import begin
from target_reset import TestStarts
from target_training import fingerprint
from warm_replay import BASE, COUNTS, FLAGS, HORIZON, WIDTH, banks, catalog, digest, pack, save


def put_bank(clone, bank):
    acc=clone.acc
    info=dict(tasks=list(acc.variant_names),tags=list(acc.state_tag_names),assets=acc.reset_assets)
    assert bank['info']==info and tuple(info['tasks'])==TASKS
    for field,key in [(acc.state_data,'state'),(acc.state_cell_indices,'cells'),
                      (clone.mu,'mu'),(clone.friction,'friction'),
                      (clone.orig_mu,'mu'),(clone.orig_friction,'friction')]:
        assert field.shape==bank[key].shape and field.dtype==bank[key].dtype
        field.copy_(bank[key])
    assert bank['material']==fingerprint([clone.mu,clone.friction])


def unchanged(actor,critic,source):
    for model,name in [(actor,'actor'),(critic,'critic')]:
        weights=source[name+'_state_dict']
        states=model.state_dict()
        assert not model.training and states.keys()==weights.keys()
        assert all(torch.equal(x.cpu(),weights[key]) for key,x in states.items())


@torch.inference_mode()
def collect(self,**kwargs):
    env=self.env
    assert not self.is_distributed and env.num_envs==4096 and env.clip_actions is None
    assert int(env.max_episode_length)==HORIZON and env.unwrapped.cfg.is_finite_horizon
    assert list(env.unwrapped.reward_manager.active_terms)==['failure','solver_fault_reward']
    actor=self.alg.actor.eval()
    critic=self.alg.critic.eval()
    source=torch.load(model,map_location='cpu',weights_only=False)
    assert digest(model)==BASE and int(source['iter'])==53000
    for net,key in [(actor,'actor'),(critic,'critic')]:
        assert not net.is_recurrent
        net.load_state_dict(source[key+'_state_dict'],strict=True)
        net.requires_grad_(False)
    unchanged(actor,critic,source)
    clone=ForkState(env)
    acc=clone.acc
    if rank==968:
        assert mode=='live'
        # Preserve the newly generated table and per-lane physical parameters.
        info=dict(tasks=list(acc.variant_names),tags=list(acc.state_tag_names),assets=acc.reset_assets)
        save(catalog(root,rank),dict(seed=rank,environment_seed=seed,info=info,
             state=acc.state_data.detach().cpu(),cells=acc.state_cell_indices.detach().cpu(),
             mu=clone.mu.cpu(),friction=clone.friction.cpu(),material=fingerprint([clone.mu,clone.friction])))
    bank=banks(root,fresh=rank==968)[rank]
    put_bank(clone,bank)
    ticket=torch.empty(env.num_envs,device=env.device,dtype=torch.long)
    sampler=TestStarts(acc.state_cell_indices,seed+27000)
    sampler.attach(acc,ticket)
    obs,sig=begin(clone,seed,None)
    assert sampler.total==env.num_envs and torch.equal(ticket,clone.lanes)
    assert torch.equal(sampler.p,sampler.q)
    print('WARM_STREAM',rank,seed,k,sig,bank['material'],flush=True)
    age=clone.raw.episode_length_buf
    stream=[[] for _ in range(4)]
    # Only keep the frozen critic encoder output and normalized raw state.
    # End at a complete start prefix, never a fixed prefix of finishes.
    max_ticks=350+int(k/env.num_envs*130)
    features=torch.empty(max_ticks,env.num_envs,WIDTH,dtype=torch.float32,device='cpu')
    closed=torch.zeros((),device=env.device,dtype=torch.long)
    for tick in range(max_ticks):
        if tick%4==0:
            temp=replay_pause(tick)
        idx=ticket.clone()
        old_age=age.long().clone()
        slot=acc.sampled_slots.long().clone()
        x=critic.get_latent(obs)
        if tick%128==0:
            assert x.shape==(env.num_envs,WIDTH) and x.dtype==torch.float32
            torch.testing.assert_close(critic.mlp(x),critic(obs),rtol=1e-5,atol=1e-5)
        features[tick].copy_(x)
        actions=actor(obs,stochastic_output=True)
        torch._assert_async(torch.isfinite(actions).all(),'nonfinite action')
        obs,r,done,info=env.step(actions)
        done=done.bool()
        flags=torch.stack([env.unwrapped.termination_manager.get_term(name) for name in FLAGS],1)
        if 'time_outs' in info or 'Info/NonfiniteRecovery' in info.get('log',{}):
            raise RuntimeError('Invalid finite-horizon transition')
        unsafe=flags[:,1:4].any(1)
        failed=(unsafe|~flags[:,4]) & done
        torch._assert_async((done==flags.any(1)).all() & ~flags[:,0].any(),'terminal/solver fault')
        torch._assert_async((flags[:,5]==(old_age+1==HORIZON)).all(),'incorrect horizon')
        torch._assert_async((r==-failed.float()).all(),'failure reward mismatch')
        torch._assert_async((age==torch.where(done,0,old_age+1)).all(),'age mismatch')
        closed.add_((done&(idx<k)).sum())
        for dest,value in zip(stream,(idx,old_age,slot,flags),strict=True):
            dest.append(value.cpu())
        if (tick+1)%64==0:
            print('WARM_PROGRESS',rank,tick+1,sampler.total,int(closed),temp,flush=True)
        if sampler.total>=k and int(closed)==k:
            break
    assert int(closed)==k
    unchanged(actor,critic,source)
    assert bank['material']==fingerprint([clone.mu,clone.friction])
    meta=dict(rank=rank,source=BASE,catalog=digest(catalog(root,rank)),k=k,lanes=env.num_envs,
              seed=seed,ticks=tick+1,horizon=HORIZON,cap=0.,signature=sig,flags=list(FLAGS),
              material=bank['material'],sampler=sampler.audit(),solver=0,actor_frozen=True,cooling='16/4')
    summary=pack(folder,stream,features[:tick+1],k,bank['cells'],meta)
    # Do not expose even aggregate check-set labels before development is locked.
    print('WARM_PACKED',rank,tick+1,summary if rank<967 else 'sealed',flush=True)


make=gym.make
def build(task,**kwargs):
    if task=='IsaacContrib-NIST-Franka':
        cfg=kwargs['cfg']
        configure(cfg,failure_only=True)
        cfg.events.reset_strategies.params['monitor_exclude_terms']=['solver_fault']
    return make(task,**kwargs)


if __name__=='__main__':
    root=Path('/mnt/mnt1/linxuan/AlphaNIST/official')
    assert os.path.ismount('/mnt/mnt1') and len(sys.argv)==3
    rank=int(sys.argv[1])
    mode=sys.argv[2]
    assert rank in COUNTS and mode in ('smoke','live')
    k=COUNTS[rank] if mode=='live' else 4096
    seed=(720000 if mode=='live' else 730000)+rank
    model=Path(os.environ['MODEL']).resolve(strict=True)
    folder=root/'target20'/'valueReplay'/f'{mode}-{rank}'
    if rank==968:
        from warm_adjust import calibrated
        calibrated(folder.parent/'fit',os.environ['NIST_WARM_CALIBRATION'])
    folder.mkdir(mode=0o700,parents=True,exist_ok=False)
    OnPolicyRunner.learn=collect
    gym.make=build
    raise SystemExit(run_train_cli(['--rl_library','rsl_rl','--task','IsaacContrib-NIST-Franka',
                     '--num_envs','4096','--seed',str(seed),'--max_iterations','1','agent.algorithm.gamma=1.0']))
