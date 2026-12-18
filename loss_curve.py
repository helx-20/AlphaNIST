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
    assert DEVICE=="cpu" and 0<=idx<15
    torch.set_num_threads(6)
    rounds=(3,7,15,32,32)[idx//3]
    size=800000 if idx>=12 else 12800+12100*rounds
    seed=731+idx%3
    outdir=ROOT/"loss_curve"
    outdir.mkdir(exist_ok=True)
    name=outdir/f"{size}_{seed}"
    manifest=Path("scale_manifest.json")
    valid=Path("valid_manifest.json")
    rec=sorted(json.loads(manifest.read_text()),key=lambda r:r["idx"])
    val=json.loads(valid.read_text())
    assert [r["idx"] for r in rec+val]==list(range(680))
    verify(BASE)
    policy=TorchPolicy(BASE,TASKS)
    assert policy.remap.tolist()==list(range(20))
    pts=policy.pts
    a,y,e,t=read_split("train")
    b,z,f,u=expanded()
    base=torch.from_numpy(np.concatenate([a[:,:1110],b]))
    y0=np.concatenate([y,z])
    assert len(np.unique(np.concatenate([e,f])))==12800
    del a,b
    train_records=rec[:rounds*20]
    extra_digest=None
    if idx>=12:
        path=Path("extra_manifest.json")
        extra=json.loads(path.read_text())
        assert [r["idx"] for r in extra]==list(range(680,1340))
        train_records+=extra
        extra_digest=digest(path)
    assert all(r["split"]=="train" for r in train_records)
    x,j,y,_,_,ep=read_shards(train_records)
    assert len(np.unique(ep))+12800==size
    labels=torch.from_numpy(np.concatenate([y0,y])).long()
    stats=moments(base,x,j,pts)
    v,w,vy,_,_,ve=read_shards(val)
    assert len(np.unique(ve))==20000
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
    torch.save(dict(model=best,seed=seed,episodes=size,epoch=best_epoch,nominal=digest(BASE),
                    manifest=digest(manifest),extra=extra_digest,valid=digest(valid),neg_keep=NEG_KEEP),name.with_suffix(".pt"))
    d,k,dy,dt,left,de=read_shards(rec[640:])
    scores=torch.cat([net.score(features(pts,r,s)) for r,s in zip(d.split(8192),k.split(8192))]).numpy()
    assert np.isfinite(scores).all() and np.array_equal(de[dt==0],np.arange(20000))
    np.savez(name.with_suffix(".npz"),score=scores)
    result=dict(size=size,seed=seed,best_epoch=best_epoch,history=history,
                positive_steps=int(labels.sum()),steps=len(labels),all_steps=metrics(dy,scores))
    name.with_suffix(".json").write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")
    print("DONE",size,seed,best_epoch,result["all_steps"],flush=True)


if __name__=="__main__":
    main(int(sys.argv[1]))
