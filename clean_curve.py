"""Train on nested balanced whole-episode banks. Stop on independent validation CE."""
import copy

import json
import sys
from pathlib import Path
import numpy as np
import torch
from scale_fit import features,read_shards,moments,train,DEVICE
from frozen_rollout import ROOT,TASKS,BASE,digest,verify,TorchPolicy
from split_curve import expanded
from step_model import read_split,NEG_KEEP,metrics,infer


def main(idx):
    assert DEVICE=="cpu" and 0<=idx<6
    torch.set_num_threads(6)
    manifest=Path("clean_manifest.json")
    rec=json.loads(manifest.read_text())
    assert [r["idx"] for r in rec]==list(range(1380))
    size=(400000,800000)[idx//3]
    seed=731+idx%3
    outdir=ROOT/"clean_curve"
    outdir.mkdir(exist_ok=True)
    name=outdir/f"{size}_{seed}"
    keep=[r for r in rec if r["split"]=="train" and (idx>=3 or r["idx"]<640 or r["idx"]>=1340)]
    val=[r for r in rec if r["split"]=="valid"]
    diag=[r for r in rec if r["split"]=="diag"]
    assert sum(r["n"]+r["dropped"] for r in keep)==size and len(val)==len(diag)==20
    verify(BASE)
    policy=TorchPolicy(BASE,TASKS)
    assert policy.remap.tolist()==list(range(20))
    pts=policy.pts
    base=torch.empty((0,1110))
    x,j,y,_,_,ep=read_shards(keep,clean=True)
    count=sum(r["n"] for r in keep)
    assert ep.max()+1==count
    labels=torch.from_numpy(y).long()
    del y,ep,_
    stats=moments(base,x,j,pts)
    v,w,vy,_,_,ve=read_shards(val,clean=True)
    assert ve.max()+1==sum(r["n"] for r in val)
    val_x=[features(pts,r,s) for r,s in zip(v.split(8192),w.split(8192))]
    val_y=torch.from_numpy(vy).float()
    weights=torch.where(val_y>0,1.,NEG_KEEP)
    del v,w
    history=[]
    best_loss=reference=float("inf")
    best_epoch=last_gain=0
    best=None

    @torch.no_grad()
    def observe(epoch,net,train_ce,updates,count):
        nonlocal best_loss,best_epoch,best,reference,last_gain
        logits=torch.cat([net(r) for r in val_x])
        odds=logits[:,1]-logits[:,0]
        bce=torch.nn.functional.binary_cross_entropy_with_logits
        ce=float((bce(odds,val_y,reduction="none")*weights).double().sum()/weights.double().sum())
        natural=float(bce(odds+np.log(NEG_KEEP),val_y))
        assert np.isfinite([ce,natural,train_ce]).all()
        if ce<best_loss:
            best_loss,best_epoch,best=ce,epoch,copy.deepcopy(net.state_dict())
        if ce<reference*.999:
            reference,last_gain=ce,epoch
        row=dict(epoch=epoch,train_ce=train_ce,valid_ce=ce,natural_ce=natural,updates=updates,count=count)
        history.append(row)
        print(size,seed,row,flush=True)
        return epoch-last_gain>=6

    net=train(base,x,j,labels,pts,stats,seed,epochs=None,observer=observe)
    del val_x,x,j,base
    net.load_state_dict(best)
    torch.save(dict(model=best,seed=seed,episodes=count,epoch=best_epoch,nominal=digest(BASE),
                    manifest=digest(manifest),neg_keep=NEG_KEEP),name.with_suffix(".pt"))
    d,k,dy,dt,left,de=read_shards(diag,clean=True)
    scores=torch.cat([net.score(features(pts,r,s)) for r,s in zip(d.split(8192),k.split(8192))]).numpy()
    assert np.isfinite(scores).all() and np.array_equal(de[dt==0],np.arange(sum(r["n"] for r in diag)))
    np.savez(name.with_suffix(".npz"),score=scores)
    result=dict(size=size,kept=count,seed=seed,best_epoch=best_epoch,history=history,
                positive_steps=int(labels.sum()),steps=len(labels),all_steps=metrics(dy,scores))
    name.with_suffix(".json").write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")
    print("DONE",size,seed,best_epoch,result["all_steps"],flush=True)


if __name__=="__main__":
    main(int(sys.argv[1]))
