"""Nested whole-episode learning curve on one fixed diagnostic bank."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from frozen_rollout import ROOT, BASE, TASKS, digest, verify
from state_reset import train_fold
from step_model import read_split, metrics, infer


def expanded():
    arrays=[]
    for j,task in enumerate(TASKS):
        path=ROOT/"extra"/(task+"_steps.npz")
        z=np.load(path)
        assert z["bank"]==digest(ROOT/"extra"/(task+"_train.npz")) and z["model"]==digest(BASE)
        e,t,out=z["episode"],z["tick"],z["out"]
        assert np.array_equal(np.bincount(e),out[:,3])
        assert (t>=0).all() and (t<out[e,3]).all() and len(np.unique(e*375+t))==len(e)
        arrays.append((z["x"],1-out[e,0],6400+320*j+e,t))
    return tuple(map(np.concatenate,zip(*arrays)))


def evaluate(extended):
    verify(BASE)
    x,y,e,t=read_split("train")
    x=x[:,:1110]
    ev,ey,ee,et=read_split("eval")
    ev=torch.as_tensor(ev[:,:1110],device="cuda")
    remain=np.bincount(ee)[ee]-et
    masks={"all":np.ones(len(ee),bool),"first":et==0,
           "early":(et>0)&(remain>10),"last10":remain<=10}
    grid=[1600,3200,6400]
    if extended:
        x,y,e,t=[np.concatenate(v) for v in zip((x,y,e,t),expanded())]
        grid=[12800]
    data=torch.as_tensor(x,dtype=torch.float32,device="cuda")
    target=torch.as_tensor(y,dtype=torch.long,device="cuda")
    groups=np.concatenate([np.load(ROOT/"banks"/(s+"_train.npz"))["family"]+5*j for j,s in enumerate(TASKS)])
    results=[]
    for seed in (731,732,733):
        rng=np.random.default_rng(seed)
        order=np.stack([rng.permutation(np.flatnonzero(groups==j)) for j in range(100)])
        assert order.shape==(100,64)
        for n in grid:
            ids=order[:,:n//100].ravel() if n<=6400 else np.arange(n)
            keep=np.isin(e,ids)
            assert len(np.unique(e[keep]))==n
            net=train_fold(data,target,torch.as_tensor(keep,device="cuda"),seed)
            pred=infer(net,ev)
            tr=infer(net,data[torch.as_tensor(keep,device="cuda")])
            result=dict(seed=seed,episodes=n,failures=int(y[keep&(t==0)].sum()),
                        train=metrics(y[keep],tr),
                        held_out={k:metrics(ey[v],pred[v]) for k,v in masks.items()})
            results.append(result)
            print(seed,n,result["failures"],result["train"]["auc"],
                  [round(a["auc"],4) for a in result["held_out"].values()],flush=True)
    file=ROOT/("curve_extra.json" if extended else "curve_base.json")
    file.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    if extended:
        results=json.loads((ROOT/"curve_base.json").read_text())+results
        Path("split_curve.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    evaluate("--extra" in sys.argv)
