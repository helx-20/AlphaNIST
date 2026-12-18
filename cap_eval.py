"""Matched diagnostic. Only cap the first seven action components before env.step."""
import sys
import json
import numpy as np
import torch
from assembly_policy.sim.scene import ARM_KP,ARM_KD
from frozen_rollout import BASE,ROOT,TASKS,TorchPolicy,verify,digest,compact,BatchedAssemblyEnv,env_config
from pathlib import Path

FACTORS=(None,.9,.6)


def limits(env):
    scale=np.asarray(env.ecfg.action_scale_joints)
    assert scale.shape==(7,) and (scale>0).all()
    return env.vlim*np.asarray(ARM_KD)/np.asarray(ARM_KP)/scale


@torch.inference_mode()
def run(j):
    verify(BASE)
    task=TASKS[j]
    seed=61000640+j
    bank=Path("shards/data")/str(640+j)/f"{task}_diag.npz"
    ref={r["idx"]:r for r in json.loads(Path("scale_manifest.json").read_text())}[640+j]
    assert digest(bank)==ref["bank"]
    states=np.load(bank)["states"]
    n=len(states)
    assert n==1000
    policy=TorchPolicy(BASE,[task])
    cfg=env_config(policy.args,28)
    envs=[BatchedAssemblyEnv([task],np.zeros(n,int),cfg) for _ in FACTORS]
    ids=[np.arange(n) for _ in envs]
    lim=limits(envs[0])
    horizon=envs[0].horizon
    assert horizon==375
    noise=torch.randn(horizon,n,8,generator=torch.Generator().manual_seed(seed))
    # 0 success, 1 overspeed without instability, 2 unstable, 3 timeout
    result=np.full((len(envs),n),-1,int)
    length=np.zeros_like(result)
    clips=np.zeros_like(result)
    first=np.full_like(result,-1)
    maxratio=np.zeros_like(result,dtype=float)
    try:
        for env in envs:
            env.set_states(np.arange(n),states)
        for t in range(horizon):
            union=np.unique(np.concatenate(ids))
            if not len(union):
                break
            for k,(env,factor) in enumerate(zip(envs,FACTORS)):
                rows=ids[k]
                if not len(rows):
                    continue
                # Align shape and position across arms even after terminations differ.
                ix=np.searchsorted(union,rows)
                pad=np.zeros(len(union),int)
                pad[ix]=np.arange(len(rows))
                obs=env.observe()
                def f(key):
                    return torch.as_tensor(obs[key][pad],dtype=torch.float32)
                pts=policy.pts(policy.remap[obs["task"][pad]],f("tcp_p"),f("tcp_R"),f("part_p"),f("part_q"),f("finger"))
                d=policy.model.dist(pts,f("proprio"))
                a=(d.mean[ix]+noise[t,rows]*d.stddev[ix]).numpy().astype(float)
                assert np.isfinite(a).all()
                ratio=np.max(abs(a[:,:7])/lim,axis=1)
                maxratio[k,rows]=np.maximum(maxratio[k,rows],ratio)
                if factor is not None:
                    changed=rows[ratio>factor]
                    clips[k,changed]+=1
                    first[k,changed[first[k,changed]<0]]=t
                    a[:,:7]=np.clip(a[:,:7],-factor*lim,factor*lim)
                _,done,info=env.step(a)
                if done.any():
                    end=rows[done]
                    outcome=np.stack([info["success"],info["safety"]&~info["unstable"],
                                      info["unstable"],info["timeout"]],axis=1)[done]
                    assert (outcome.sum(1)==1).all()
                    result[k,end]=outcome.argmax(1)
                    length[k,end]=t+1
                    ids[k]=rows[~done]
                    if len(ids[k]):
                        compact(env,~done)
    finally:
        for env in envs:
            env.close()
    assert (result>=0).all()
    for k,factor in enumerate(FACTORS[1:],1):
        same=maxratio[0]<=factor
        assert np.array_equal(same,clips[k]==0)
        assert np.array_equal(result[k,same],result[0,same])
        assert np.array_equal(length[k,same],length[0,same])
    old=np.load(bank.parent/"steps.npz")["out"]
    assert digest(bank.parent/"steps.npz")==ref["sha256"]
    old_diff=int(np.sum(old[:,0]!=(result[0]==0)))
    folder=ROOT/"caps"
    folder.mkdir(exist_ok=True)
    tmp=folder/f"{task}.tmp.npz"
    np.savez(tmp,task=task,seed=seed,bank=digest(bank),model=digest(BASE),result=result,
             length=length,clips=clips,first=first,maxratio=maxratio,lim=lim,old_diff=old_diff)
    tmp.replace(folder/f"{task}.npz")
    print(task,old_diff,[np.bincount(x,minlength=4).tolist() for x in result],flush=True)


if __name__=="__main__":
    run(int(sys.argv[1]))
