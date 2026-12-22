"""Observe both pre-action scores on the same uncapped, unbranched diagnostic paths."""
from pathlib import Path
import json
import os

import torch

from advantage_check import sha_file
from device_cooling import temperature
from drift_plan import HORIZON, LANES, TICKS, WARM
from frozen_harvest import begin
from safety_timing import FROZEN, network
from state_risk import digest
from target_reset import TestStarts

SEED = 815730


def build_config(cfg, timing):
    assert cfg['it'] in (53000,54000) and cfg['score_sha']['equal']==FROZEN
    assert cfg['cap']==0. and cfg['horizon']==HORIZON
    return dict(iteration=cfg['it'],policy=cfg['sha'],catalog=cfg['panel'],lab_seed=cfg['env_seed'],
                run=SEED,slot_seed=SEED+27000,actor_seed=SEED+24000,columns=cfg['columns'],
                frozen=FROZEN,timing=timing,lanes=LANES,ticks=TICKS,horizon=HORIZON,warm=WARM,
                training_limits=False,action_selection=False)


def gather(clone, actor, nets, step):
    env, acc = clone.env,clone.acc
    sampler = TestStarts(acc.state_cell_indices, SEED+27000)
    ticket = torch.arange(LANES, device=env.device)
    reset = sampler.attach(acc,ticket)
    frames = torch.empty((TICKS,LANES,294),device='cpu',dtype=torch.float32)
    tape, scores = [], []
    try:
        obs, signature = begin(clone, SEED, None)
        for tick in range(TICKS):
            slot = acc.sampled_slots.clone()
            root = ticket.clone()
            age = clone.raw.episode_length_buf.clone()
            cloud = obs['perception'].reshape(LANES,768,3)[:,::16].flatten(1)
            x = torch.cat((obs['policy'],cloud),1)
            assert x.shape==(LANES,294) and x.dtype==frames.dtype
            frames[tick].copy_(x)
            scores.append(torch.stack([net(x).softmax(1)[:,1] for net in nets],1))
            obs, done, flags = step(env,actor(obs,stochastic_output=True))
            unsafe = flags[:,1:4].any(1)
            failed = unsafe | (done & ~flags[:,4])
            tape.append(torch.stack((root,slot,age,done,failed,unsafe),1).int())
            clone.restore(done)
            if (tick+1)%320==0:
                print('TIMING_TICK',tick+1,temperature(),flush=True)
    finally:
        acc._sampler.reset = reset
    for piece in frames.split(32):
        assert torch.isfinite(piece).all()
    out = dict(signature=signature, cells=acc.state_cell_indices.cpu().long(), starts=sampler.total,
               tape=torch.stack(tape).cpu(), scores=torch.stack(scores).cpu())
    assert torch.all((out['scores']>=0)&(out['scores']<=1))
    return out,frames


def run(root, cfg, clone, actor, equal, step):
    file = root/'rollouts/StableAhead8.pt'
    stamp = digest(file)
    assert stamp==os.environ['NIST_TIMING_MODEL_SHA']
    assert json.loads(file.with_suffix('.json').read_text())['sha']==stamp
    model = network(file,clone.env.device)
    directory = root/'balanced20'/('timing'+str(cfg['it']))
    directory.mkdir(mode=0o700,exist_ok=False)
    report,frames = gather(clone,actor,[equal,model],step)
    clone.restore(torch.ones_like(clone.lanes,dtype=torch.bool))
    assert torch.equal(clone.orig_mu,clone.mu) and torch.equal(clone.orig_friction,clone.friction)
    dest = directory/'features.pt'
    with dest.open('xb') as f:
        torch.save(frames,f)
    del frames
    report.update(config=build_config(cfg,stamp),features=sha_file(dest))
    assert digest(file)==stamp
    with (directory/'stream.pt').open('xb') as f:
        torch.save(report,f)
    print('TIMING_CAPTURE',cfg['it'],report['features'],digest(directory/'stream.pt'),flush=True)
