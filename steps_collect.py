"""Replay the frozen trajectories and attach the terminal label to every live pre-action step."""
import sys
import numpy as np
import torch
from frozen_rollout import TASKS, BASE, ROOT, TorchPolicy, roll, verify, digest


def collect(split, task):
    assert str(ROOT) == 'frozen317' and split in ('train','eval')
    verify(BASE)
    name = f"{task}_{split}.npz"
    bank = ROOT/"banks"/name
    dest = ROOT/"steps"/name
    dest.parent.mkdir(exist_ok=True)
    prior = np.load(ROOT/"base"/name)
    assert prior["model"] == digest(BASE) and prior["bank"] == digest(bank)
    if dest.exists():
        return
    policy = TorchPolicy(BASE,[task])
    policy.model.requires_grad_(False)
    states = np.load(bank)["states"]
    rows, features, ticks = [], [], []
    def record(ids,t,pts,prop,act):
        rows.append(ids.copy())
        ticks.append(np.full(len(ids),t,dtype=np.int16))
        features.append(torch.cat((pts,prop,act),1).numpy().copy())
    out = roll(policy,task,states,int(prior["seed"]),6,record)
    ids = np.concatenate(rows)
    x = np.concatenate(features)
    assert np.array_equal(out,prior["outcomes"]), (task, np.sum(np.any(out!=prior["outcomes"],axis=1)))
    assert np.array_equal(np.bincount(ids),out[:,3])
    assert np.isfinite(x).all() and x.shape[1] == 960+150+8
    y = (1-out[ids,0]).astype(np.uint8)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez(tmp,x=x,y=y,episode=ids,step=np.concatenate(ticks),outcomes=out,bank=prior["bank"],model=prior["model"])
    tmp.replace(dest)
    print(task,split,len(y),int(y.sum()),flush=True)


if __name__=="__main__":
    collect(*sys.argv[1:])
