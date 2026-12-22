"""Frozen-policy starts and new independent continuations. No optimizer calls."""
import os
from pathlib import Path

import warp as wp
wp.config.enable_backward=False
import gymnasium as gym
import torch
from isaaclab_rl.entrypoints import run_train_cli
from rsl_rl.runners import OnPolicyRunner

from branch_gate import replay
from cause_risk import network
from device_cooling import replay_pause,temperature
from drift_plan import CLOCK,HORIZON,LANES,ROUNDS,SEED,TICKS,WARM,plan
from drift_source import ENV_SEED,bindings
from five import configure
from fork_panel import FLAGS
from fork_state import ForkState
from frozen_harvest import begin
from state_risk import digest,load
from target_reset import TestStarts


root=Path('/mnt/mnt1/linxuan/AlphaNIST/official')
assert os.path.ismount('/mnt/mnt1')
iteration=int(os.environ['DRIFT_ITERATION'])
cfg,model,panel,parent,weights=bindings(root,iteration)
directory=root/'balanced20'/f'drift{iteration}'
make=gym.make


def build(task,**kwargs):
    if task=='IsaacContrib-NIST-Franka':
        settings=kwargs['cfg']
        configure(settings,official=True)
        settings.episode_length_s=HORIZON/25
        settings.events.reset_strategies.params['monitor_exclude_terms']=['solver_fault']
    return make(task,**kwargs)


class Step:
    def __init__(self):
        self.ticks=0

    def __call__(self,env,action):
        replay_pause(self.ticks)
        torch._assert_async(torch.isfinite(action).all(),'nonfinite action')
        obs,_,done,info=env.step(action)
        self.ticks+=1
        if 'Info/NonfiniteRecovery' in info.get('log',{}):
            raise RuntimeError('Nonfinite recovery in drift probe')
        flags=torch.stack([env.unwrapped.termination_manager.get_term(name) for name in FLAGS],1)
        torch._assert_async((done.bool()==flags.any(1)).all()&~flags[:,0].any(),'invalid termination')
        return obs,done.bool(),flags


def gather(clone,actor,nets,step):
    env,acc=clone.env,clone.acc
    sampler=TestStarts(acc.state_cell_indices,SEED+27000)
    ticket=torch.arange(LANES,device=env.device)
    reset=sampler.attach(acc,ticket)
    frames=[]
    scores=[]
    stream=[]
    tape=[]
    try:
        obs,signature=begin(clone,SEED,None)
        for tick in range(TICKS):
            slot=acc.sampled_slots.clone()
            root_id=ticket.clone()
            age=clone.raw.episode_length_buf.clone()
            cloud=obs['perception'].reshape(LANES,768,3)[:,::16].flatten(1)
            x=torch.cat((obs['policy'],cloud),1)
            stream.append(nets[1](x).softmax(1)[:,1])
            if WARM<=tick<WARM+CLOCK*ROUNDS and tick%CLOCK==0:
                scores.append(torch.stack((nets[0](x).softmax(1)[:,1],stream[-1]),1).cpu())
                state={**clone.buffers(),'state':clone.state(clone.lanes)}
                state.update({'obs_'+k:v for k,v in obs.items()})
                frames.append({k:v.to('cpu',copy=True) for k,v in state.items()})
            obs,done,flags=step(env,actor(obs,stochastic_output=True))
            unsafe=flags[:,1:4].any(1)
            failed=unsafe|(done&~flags[:,4])
            tape.append(torch.stack((root_id,slot,age,done,failed,unsafe),1).int())
            clone.restore(done)
            if (tick+1)%320==0:
                print('DRIFT_STREAM',tick+1,len(frames),temperature(),flush=True)
    finally:
        acc._sampler.reset=reset
    assert len(frames)==len(scores)==ROUNDS
    tape=torch.stack(tape).cpu()
    cells=acc.state_cell_indices.cpu().long()
    scores=torch.stack(scores)
    times=torch.arange(ROUNDS)*CLOCK+WARM
    task=cells[tape[times,:,1].long()]%5
    choices=plan(task.numpy(),tape[times,:,2].numpy(),scores.numpy())
    picks={k:torch.from_numpy(v) for k,v in choices.items()}
    round_id,lane=picks['tickets'][:,[1,3]].long().T
    assert len(lane)>0
    # Preserve just the selected frames. Use one index per row of the ticket ledger.
    counts=torch.bincount(round_id,minlength=ROUNDS)
    assert torch.all(round_id.diff()>=0)
    states={}
    for key in frames[0]:
        pieces=[frame[key][ids] for frame,ids in zip(frames,lane.split(counts.tolist()),strict=True)]
        states[key]=torch.cat(pieces)
    assert torch.equal(states['age'],tape[times[round_id],lane,2])
    assert torch.equal(states['slot'],tape[times[round_id],lane,1])
    assert torch.equal(states['cell'],cells[states['slot'].long()])
    return dict(cfg=cfg,signature=signature,cells=cells,scores=scores,tape=tape,
                starts=sampler.total,states=states,stream=torch.stack(stream).cpu(),**picks)


@torch.inference_mode()
def simulate(self,**kwargs):
    env=self.env
    assert not self.is_distributed and env.num_envs==LANES and env.clip_actions is None
    assert int(env.max_episode_length)==HORIZON
    actor=self.alg.actor.eval()
    assert not actor.is_recurrent
    params=load(model)['actor_state_dict']
    actor.load_state_dict(params,strict=True)
    actor.requires_grad_(False)
    base=load(parent)['summary']
    nets=[network(p,base,env.device) for p in weights]
    clone=ForkState(env)
    acc=clone.acc
    ref=load(panel)
    assert ref['bank']['info']==dict(tasks=list(acc.variant_names),tags=list(acc.state_tag_names),
                                   assets=acc.reset_assets)
    acc.state_data.copy_(ref['bank']['state'])
    acc.state_cell_indices.copy_(ref['bank']['cells'])
    sample=ref['states']
    assert torch.equal(clone.mu.cpu()[sample['lane']],sample['mu'])
    assert torch.equal(clone.friction.cpu()[sample['lane']],sample['friction'])
    del ref,sample
    print('DRIFT_START',iteration,cfg['sha'],cfg['score_sha']['equal'],flush=True)
    if os.getenv('NIST_TIMING_MODEL_SHA'):
        assert not os.getenv('DRIFT_FIRST') and not os.getenv('DRIFT_FOLLOW')
        from timing_stream import run
        run(root,cfg,clone,actor,nets[1],Step())
        assert digest(model)==cfg['sha']
        assert all(torch.equal(v.cpu(),params[k]) for k,v in actor.state_dict().items())
        print('TIMING_STREAM_OK',iteration,flush=True)
        return
    if os.getenv('DRIFT_FOLLOW')=='1':
        assert iteration==53000 and not os.getenv('DRIFT_FIRST')
        from drift_follow import run
        run(root,clone,actor,Step(),lambda:replay_pause(0))
        return
    if os.getenv('DRIFT_FIRST')=='1':
        assert iteration==53000
        from drift_first import run
        run(root,clone,actor,Step(),lambda:replay_pause(0))
        return
    path=directory/'sources.pt'
    dest=directory/'gate.pt'
    assert not dest.exists()
    step=Step()
    if path.exists():
        data=load(path)
        assert data['cfg']==cfg and torch.equal(data['cells'],acc.state_cell_indices.cpu())
    else:
        directory.mkdir(mode=0o700,exist_ok=False)
        data=gather(clone,actor,nets,step)
        with path.open('xb') as f:
            torch.save(data,f)
    print('DRIFT_SOURCES',len(data['tickets']),data['signature'],flush=True)
    states={k:v.to(env.device) for k,v in data['states'].items()}
    result=replay(clone,actor,states,step,lambda:replay_pause(0),SEED,HORIZON)
    clone.restore(torch.ones_like(clone.lanes,dtype=torch.bool))
    assert torch.equal(clone.orig_mu,clone.mu) and torch.equal(clone.orig_friction,clone.friction)
    assert all(torch.equal(v.cpu(),params[k]) for k,v in actor.state_dict().items())
    assert digest(model)==cfg['sha']
    with dest.open('xb') as f:
        torch.save(dict(cfg=cfg,source=digest(path),signature=data['signature'],**result),f)
    print('DRIFT_DONE',iteration,len(data['tickets']),result['ticks'],flush=True)


gym.make=build
OnPolicyRunner.learn=simulate
raise SystemExit(run_train_cli(['--rl_library','rsl_rl','--task','IsaacContrib-NIST-Franka',
                              '--num_envs',str(LANES),'--seed',str(ENV_SEED),'--max_iterations','1']))
