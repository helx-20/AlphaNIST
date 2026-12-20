"""Probe a frozen policy only. No optimizer update or checkpoint output."""
import os
import torch
import warp as wp
wp.config.enable_backward=False
from rsl_rl.runners import OnPolicyRunner

@torch.inference_mode()
def probe(self,**kwargs):
    from clone_state import Clone
    env=self.env
    raw=env.unwrapped
    actor=self.alg.actor.eval()
    obs=env.get_observations()
    for _ in range(32):
        obs=env.step(actor(obs,stochastic_output=True))[0]
    clone=Clone(raw,debug=True)
    ids=clone.acc.sampled_cells%5
    pairs=[]
    for i in range(5):
        sel=torch.where((ids==i)&(raw.episode_length_buf>3))[0]
        pairs.append(sel[:100].reshape(50,2))
    src,dst=torch.cat(pairs).T
    clone.copy(src,dst,obs)
    for step in range(5):
        action=actor(obs,stochastic_output=True)
        action[dst]=action[src]
        obs,_,done,_=env.step(action)
        assert not raw.termination_manager.get_term('solver_fault').any()
        print('PARITY',step,len(src),int((done[dst]!=done[src]).sum()),flush=True)
        keep=~(done[dst].bool()|done[src].bool())
        src,dst=src[keep],dst[keep]
        for k,x in obs.items():
            err=(x[src]-x[dst]).abs().flatten(1).amax(1)
            print('OBSERR',k,err.median().item(),err.max().item(),flush=True)
        clone.check(src,dst)
    clone.restore(torch.ones(raw.num_envs,dtype=torch.bool,device=env.device))
    assert torch.equal(clone.mu,clone.orig_mu) and torch.equal(clone.friction,clone.orig_friction)
    print('END_PROBE',flush=True)

OnPolicyRunner.learn=probe
# Probe never stages a checkpoint. Keep the step guard but skip its save-only tail.
import commit_guard
install=commit_guard.install
def probe_install(runner,factor):
    install(runner,factor)
    return lambda: None
commit_guard.install=probe_install
import train
