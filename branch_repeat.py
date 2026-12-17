"""Repeat the original mixed pools with four fresh shared suffix noise streams."""
import sys
import json
from pathlib import Path
import torch
import numpy as np
from branch import (BASE, ROOT, TASKS, TorchPolicy, verify, digest, compact, env_config,
                    BatchedAssemblyEnv, choose_rows, snapshots, FIELDS, K, observe)

R=4


@torch.inference_mode()
def repeat(task):
    assert str(ROOT)=="frozen317"
    j=TASKS.index(task)
    name=task+"_train.npz"
    prior=ROOT/"branches"/name
    z=np.load(prior)
    old=1-z["outcomes"][:,:,0]
    take=np.flatnonzero(np.ptp(old,axis=1)>0)
    if not len(take):
        return
    src=ROOT/"steps"/name
    assert z["source"]==digest(src) and z["model"]==digest(BASE)
    steps=np.load(src)
    out=steps["outcomes"]
    bank=np.load(ROOT/"banks"/name)
    rows=choose_rows(out,bank["family"],np.random.default_rng(31280+j))
    env=BatchedAssemblyEnv([task],np.zeros(len(rows),int),env_config(verify(BASE)["args"],4))
    policy=TorchPolicy(BASE,[task])
    try:
        lookup=np.full((len(out),env.horizon),-1,int)
        lookup[steps["episode"],steps["step"]]=np.arange(len(steps["episode"]))
        p=snapshots(env,bank,rows,steps["x"],lookup,out)
        assert np.array_equal(p,z["parent"]) and np.array_equal(env.t[::K],z["tick"])
        sel=(np.repeat(take,R)[:,None]*K+np.arange(K)).ravel()
        for key in FIELDS:
            setattr(env,key,getattr(env,key)[sel].copy())
        env.N=len(sel)
        x=z["x"].reshape(-1,1118)[sel]
        assert np.allclose(observe(policy,env)[0].numpy(),x[:,:-8],atol=1e-5,rtol=1e-5)
        ids=np.arange(len(sel))
        failed=np.full(len(sel),-1,dtype=int)
        gen=torch.Generator().manual_seed(81500+j)
        for t in range(env.horizon):
            if not t:
                action=x[:,-8:]
            else:
                _,d=observe(policy,env)
                eps=torch.randn((len(take)*R,8),generator=gen)[ids//K]
                action=(d.mean+d.stddev*eps).numpy()
            _,done,info=env.step(action)
            failed[ids[done]]=1-info["success"][done]
            ids=ids[~done]
            if not len(ids):
                break
            compact(env,~done)
        assert not len(ids) and (failed>=0).all()
        folder=ROOT/"repeat_pools"
        folder.mkdir(exist_ok=True)
        np.savez(folder/name,failed=failed.reshape(-1,R,K),source=digest(prior),take=take)
        print(task,len(take),flush=True)
    finally:
        env.close()


def report():
    items=[]
    for j,task in enumerate(TASKS):
        name=task+"_train.npz"
        prior=ROOT/"branches"/name
        z=np.load(prior)
        old=1-z["outcomes"][:,:,0]
        take=np.flatnonzero(np.ptp(old,axis=1)>0)
        if not len(take):
            continue
        r=np.load(ROOT/"repeat_pools"/name)
        assert r["source"]==digest(prior) and np.array_equal(take,r["take"])
        items.append((old[take],r["failed"],z["parent"][take]+320*j))
    old,new,parents=map(np.concatenate,zip(*items))
    assert len(old)==60 and len(np.unique(parents))==43
    delta=(new*old[:,None]).sum(2)/old.sum(1)[:,None]-(new*(1-old[:,None])).sum(2)/(K-old.sum(1))[:,None]
    mixed=np.ptp(new,axis=2)>0
    result=dict(pools=len(old),parents=len(np.unique(parents)),repeats=R,
                mixed_repeats=int(mixed.sum()),mixed_at_least_once=int(mixed.any(1).sum()),
                mixed_every_time=int(mixed.all(1).sum()),
                same_all_eight_labels=int((new==old[:,None]).all(2).sum()),
                mean_within_pool_failure_rate_difference=float(delta.mean()))
    print(result)
    Path("branch_repeat.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    repeat(sys.argv[1]) if len(sys.argv)>1 else report()
