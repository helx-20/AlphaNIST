"""Replay disjoint, freshly generated training rows on the same frozen policy."""
import sys
import numpy as np
import torch
from frozen_rollout import TASKS, BASE, ROOT, verify, digest, roll, TorchPolicy

def collect(task):
    assert str(ROOT)=="frozen317"
    verify(BASE)
    src=ROOT/"extra"/(task+"_train.npz")
    dest=ROOT/"extra"/(task+"_steps.npz")
    states=np.load(src)["states"]
    seed=408310+TASKS.index(task)
    if dest.exists():
        kept=np.load(dest)
        assert kept["model"]==digest(BASE) and kept["bank"]==digest(src) and kept["seed"]==seed
        return
    features,ids,ticks=[],[],[]
    def record(rows,t,pts,prop,action):
        features.append(torch.cat((pts,prop),1).numpy().copy())
        ids.append(rows.copy())
        ticks.append(np.full(len(rows),t,np.int16))
    out=roll(TorchPolicy(BASE,[task]),task,states,seed,5,record)
    e=np.concatenate(ids)
    x=np.concatenate(features)
    assert np.array_equal(np.bincount(e),out[:,3]) and np.isfinite(x).all()
    tmp=dest.with_suffix(".tmp.npz")
    np.savez(tmp,x=x,episode=e,tick=np.concatenate(ticks),out=out,
             model=digest(BASE),bank=digest(src),seed=seed)
    tmp.replace(dest)
    print(task,len(e),int((1-out[:,0]).sum()),flush=True)


if __name__=="__main__":
    collect(sys.argv[1])
