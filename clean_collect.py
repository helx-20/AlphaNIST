"""Re-roll original banks, remove entire unstable episodes before saving features."""
import sys
import json
from pathlib import Path
import numpy as np
import torch
from frozen_rollout import ROOT,TASKS,TorchPolicy,BASE,verify,digest,roll
from scale_collect import KEYS,unpack


def source(idx):
    j=idx%20
    task=TASKS[j]
    if idx<1340:
        split={32:"diag",33:"valid"}.get(idx//20,"train")
        d=Path("shards/data")/str(idx)
        return d/f"{task}_{split}.npz",61000000+idx,split,d/"steps.npz","out"
    if idx<1360:
        path=ROOT/"base"/f"{task}_train.npz"
        return ROOT/"banks"/path.name,int(np.load(path)["seed"]),"train",path,"outcomes"
    assert idx<1380
    return ROOT/"extra"/f"{task}_train.npz",408310+j,"train",ROOT/"extra"/f"{task}_steps.npz","out"


def exclude(out,bad,e,t,x):
    assert bad.dtype==bool and bad.shape==(len(out),)
    assert np.all(out[bad,1]==1)
    ids=np.flatnonzero(~bad)
    keep=~bad[e]
    remap=np.full(len(out),-1,np.int16)
    remap[ids]=np.arange(len(ids))
    e=remap[e[keep]]
    assert (e>=0).all() and np.array_equal(np.bincount(e),out[ids,3])
    return dict(out=out[ids],original=ids,episode=e,tick=t[keep],x=x[keep])


def main(idx):
    j=idx%20
    task=TASKS[j]
    bank,seed,split,path,key=source(idx)
    dest=Path("shards/clean")/f"{idx}.npz"
    dest.parent.mkdir(exist_ok=True)
    verify(BASE)
    with np.load(path) as old:
        assert old["bank"]==digest(bank) and old["model"]==digest(BASE)
        assert old["seed"]==seed
        ref=old[key]
    if dest.exists():
        with np.load(dest) as z:
            assert z["bank"]==digest(bank) and z["model"]==digest(BASE) and z["seed"]==seed
        return
    states=np.load(bank)["states"]
    policy=TorchPolicy(BASE,[task])
    bad=np.zeros(len(states),bool)
    chunks,rows,ticks=[],[],[]
    def record(ids,t,obs,pts,action):
        x=np.concatenate([obs[k].reshape(len(ids),-1) for k in KEYS],1).astype(np.float32)
        if t==0:
            assert torch.equal(unpack(policy,j,torch.from_numpy(x))[:,:960],pts)
        chunks.append(x)
        rows.append(ids.astype(np.int16))
        ticks.append(np.full(len(ids),t,np.int16))
    out=roll(policy,task,states,seed,14,compact_record=record,unstable=bad)
    data=exclude(out,bad,np.concatenate(rows),np.concatenate(ticks),np.concatenate(chunks))
    assert np.isfinite(data["x"]).all()
    drift=int(np.any(out[:,:3]!=ref[:,:3],axis=1).sum())
    tmp=dest.with_suffix(".tmp.npz")
    np.savez(tmp,**data,bank=digest(bank),seed=seed,model=digest(BASE),task=task,split=split,
             dropped=int(bad.sum()),drift=drift)
    tmp.replace(dest)
    print("OK",idx,task,split,len(states),int(bad.sum()),drift,flush=True)


if __name__=="__main__":
    main(int(sys.argv[1]))
