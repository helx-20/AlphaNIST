"""Fixed-compute weighted ensemble. Only copy or merge complete pre-action states."""
from pathlib import Path
import sys
import numpy as np
import torch
from branch import observe, FIELDS
from frozen_rollout import (BASE, ROOT, TASKS, digest, verify, TorchPolicy,
                            env_config, BatchedAssemblyEnv)
from step_model import StepRisk

GROUPS=8
WIDTH=16


def resample(risk,w,first,coins,eligible=None):
    """At most one split + one unbiased merge per independent group and tick."""
    g,n=w.shape
    index=np.arange(g*n).reshape(g,n)
    after=w.copy()
    if eligible is None:
        eligible=np.ones_like(first,bool)
    used=np.zeros(g,bool)
    for j in range(g):
        if coins[j,0]>=.35:
            continue
        high=np.argmax(np.where(eligible[j]&(w[j]>=.5),risk[j],-1))
        if not eligible[j,high] or w[j,high]<.5 or risk[j,high]<.5:
            continue
        low=np.flatnonzero(eligible[j]&(w[j]<=1)&(first[j]==first[j,high])&(risk[j]<risk[j,high]-.15))
        if len(low)<2:
            continue
        a,b=low[np.argsort(risk[j,low])[:2]]
        total=w[j,a]+w[j,b]
        survivor=a if coins[j,1]*total<w[j,a] else b
        index[j,a]=j*n+survivor
        index[j,b]=j*n+high
        after[j,a]=total
        after[j,b]=after[j,high]=w[j,high]/2
        used[j]=True
    return index.ravel(),after,used


@torch.inference_mode()
def run(task,split,folder,seed_base=701820,large=False,reset_risk=False):
    assert str(ROOT)=="frozen317"
    name=task+("_we" if split else "_plain")+".npz"
    dest=folder/name
    path=ROOT/"extra"/(task+"_train.npz")
    netpath=ROOT/"state_only.pt"
    if large:
        path=Path("shards/data")/str(640+TASKS.index(task))/(task+"_diag.npz")
        netpath=ROOT/"scale_400000_731.pt"
    if reset_risk:
        assert large
        netpath=ROOT/"loss_curve"/"800000_731.pt"
    verify(BASE)
    j=TASKS.index(task)
    seed=seed_base+j
    if dest.exists():
        old=np.load(dest)
        assert old["bank"]==digest(path) and old["net"]==digest(netpath) and old["seed"]==seed
        return
    policy=TorchPolicy(BASE,[task])
    net=StepRisk(1110)
    state=torch.load(netpath,map_location="cpu",weights_only=True)
    if large:
        import json
        manifest=Path("scale_manifest.json")
        assert state["nominal"]==digest(BASE) and state["manifest"]==digest(manifest)
        if reset_risk:
            assert state["extra"]==digest(Path("extra_manifest.json"))
            assert state["valid"]==digest(Path("valid_manifest.json")) and state["epoch"]==9
        assert state["episodes"]==(800000 if reset_risk else 400000) and state["seed"]==731
        assert digest(path)=={r["idx"]:r["bank"] for r in json.loads(manifest.read_text())}[640+j]
        state=state["model"]
    net.load_state_dict(state)
    net.eval()
    starts=np.load(path)["states"]
    g,n=GROUPS,WIDTH
    m=g*n
    env=BatchedAssemblyEnv([task],np.zeros(m,int),env_config(policy.args,14 if large else 5))
    horizon=env.horizon
    assert horizon==375 and len(starts)==(1000 if large else 320)
    # Same innovation per slot and tick in both arms, independent across children.
    noise=torch.randn(horizon,m,8,generator=torch.Generator().manual_seed(seed))
    rng=np.random.default_rng(seed+100)
    meta={}
    if reset_risk:
        # Score the bank without stepping. Reinitialize all slots before rollout.
        scores=[]
        for a in range(0,len(starts),m):
            env.set_states(np.arange(m),starts[np.arange(a,a+m)%len(starts)])
            scores.append(net(observe(policy,env)[0]).softmax(1)[:,1].numpy())
        c=np.concatenate(scores)[:len(starts)].astype(float)
        v=np.exp(3*(c-c.max()))
        q=.2/len(starts)+.8*v/v.sum()
        assert np.isfinite(q).all() and np.isclose(q.sum(),1) and q.min()>=.2/len(starts)
        initial=rng.choice(len(starts),size=(horizon+1,m),p=q)
        meta=dict(q=q,score=c,initial=initial.astype(np.int16))
    else:
        initial=rng.integers(len(starts),size=(horizon+1,m))
    coins=np.random.default_rng(seed+200).random((horizon,g,2))
    rows=np.arange(m)
    env.set_states(rows,starts[initial[0]])
    w=np.ones((g,n))
    birth=rows.copy()
    first=np.ones(m,bool)
    events=[]
    splits=np.zeros(g,int)
    ess=[]
    try:
        for t in range(horizon):
            obs,dist=observe(policy,env)
            if split:
                risk=net(obs).softmax(1)[:,1].numpy().reshape(g,n)
                eligible=(env.t>0).reshape(g,n) if reset_risk else None
                idx,w,used=resample(risk,w,first.reshape(g,n),coins[t],eligible)
                if reset_risk:
                    changed=idx!=rows
                    assert np.all(env.t[changed]>0) and np.all(env.t[idx[changed]]>0)
                    assert t or not used.any()
                splits+=used
                if used.any():
                    for field in FIELDS:
                        setattr(env,field,getattr(env,field)[idx].copy())
                    birth,first=birth[idx],first[idx]
                    assert np.array_equal(idx//n,rows//n)
                    assert (w.sum(1)==n).all() and w.min()>=.25 and w.max()<=2
                    # Clone distribution parameters, never clone the sampled action.
                    act=dist.mean[idx]+noise[t]*dist.stddev[idx]
                else:
                    act=dist.mean+noise[t]*dist.stddev
            else:
                act=dist.mean+noise[t]*dist.stddev
            ess.append(n/(w*w).sum(1))
            _,done,info=env.step(act.numpy())
            if done.any():
                ix=rows[done]
                events.append(np.column_stack((ix//n,birth[ix],first[ix],w.ravel()[ix],
                              info["success"][ix],info["safety"][ix],info["timeout"][ix],
                              info["unstable"][ix],env.t[ix],np.full(len(ix),t))))
                # Keep slot mass for the next episode in this continuing process.
                first[ix]=False
                birth[ix]=(t+1)*m+ix
                env.set_states(ix,starts[initial[t+1,ix]])
    finally:
        env.close()
    assert not first.any()
    events=np.concatenate(events)
    assert (events[:,4:7].sum(1)==1).all()
    assert np.all(np.bincount(events[:,0].astype(int),weights=events[:,2]*events[:,3],minlength=g)==n)
    tmp=dest.with_suffix(".tmp.npz")
    np.savez(tmp,events=events,splits=splits,ess=np.array(ess),width=n,horizon=horizon,
             model=digest(BASE),bank=digest(path),net=digest(netpath),seed=seed,**meta)
    tmp.replace(dest)
    print(task,split,len(events),int(sum(1-events[:,4])),int(splits.sum()),flush=True)


if __name__=="__main__":
    repeat="--repeat" in sys.argv
    folder=ROOT/("ensemble_repeat" if repeat else "ensemble")
    folder.mkdir(exist_ok=True)
    for split in (False,True):
        run(sys.argv[1],split,folder,811930 if repeat else 701820)
