"""First episode per lane in official random-start play mode. No policy updates."""
import hashlib
import json
import os
from pathlib import Path

import warp as wp
wp.config.enable_backward = False
import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner
from isaaclab_rl.entrypoints import run_train_cli
from guard import execute, limits

model = Path(os.environ['MODEL'])
assert model.suffix == '.pt'
output = Path(os.environ['RESULT'])
factor = float(os.environ['NIST_CAP'])
assert factor in (0.,.9)
seed = int(os.environ.get('EVAL_SEED','7341'))
n = int(os.environ.get('LANES','512'))
make = gym.make

def random_start(task, **kwargs):
    if task == 'IsaacContrib-NIST-Franka':
        cfg = kwargs['cfg']
        cfg.play_mode()
        cfg.scene.num_envs = n
        cfg.events.reset_strategies.params['monitor_exclude_terms'] = ['solver_fault']
    return make(task, **kwargs)

@torch.inference_mode()
def evaluate(self, **kwargs):
    env = self.env
    raw = env.unwrapped
    actor = self.alg.actor
    actor.load_state_dict(torch.load(model, map_location=env.device, weights_only=False)['actor_state_dict'])
    actor.eval()
    cap = limits(env.device, factor) if factor else None
    variant = raw.event_manager.get_term_cfg('assembly_variants').func
    initial = variant.variant_ids.clone()
    obs = env.get_observations()
    digest = hashlib.sha256()
    for key in sorted(obs.keys()):
        digest.update(obs[key].cpu().contiguous().numpy().tobytes())
    flags = ['solver_fault','abnormal','assembly_contact_force','oob','success','time_out']
    result = torch.zeros((n,len(flags)),dtype=torch.bool,device=env.device)
    length = torch.zeros(n,dtype=torch.long,device=env.device)
    torch.manual_seed(seed+50000)
    for t in range(int(env.max_episode_length)):
        a = actor(obs, stochastic_output=True)
        obs,_,done,_ = env.step(execute(a,cap))
        closed = (length==0) & done.bool()
        values = torch.stack([raw.termination_manager.get_term(k) for k in flags],1)
        result |= values & closed[:,None]
        length.masked_fill_(closed,t+1)
    assert (length>0).all() and result.any(1).all()
    keep = ~result[:,0]
    d = dict(seed=seed, model=model.name, sha=hashlib.sha256(model.read_bytes()).hexdigest(),
             factor=factor,initial=digest.hexdigest(), names=list(variant.variant_names),
             excluded=int((~keep).sum()),flags=flags[1:],lane=keep.nonzero().flatten().tolist(),
             task=initial[keep].tolist(), length=length[keep].tolist(),outcome=result[keep,1:].int().tolist())
    with output.open('x') as f:
        json.dump(d,f,allow_nan=False)
    print('EVAL_DONE', int(keep.sum()),result[keep].sum(0).tolist())

gym.make = random_start
OnPolicyRunner.learn = evaluate
raise SystemExit(run_train_cli(['--rl_library','rsl_rl','--task','IsaacContrib-NIST-Franka',
                                '--num_envs',str(n),'--seed',str(seed),'--max_iterations','1']))
