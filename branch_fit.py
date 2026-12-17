"""Five-fold parent-disjoint branch experiment. No eval-bank data."""
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from frozen_rollout import BASE, ROOT, TASKS, digest, verify
from branch import choose_rows
from action_choice import exponential


def read():
    assert str(ROOT)=="frozen317"
    verify(BASE)
    data=[]
    for j,task in enumerate(TASKS):
        name=task+"_train.npz"
        base=np.load(ROOT/"base"/name)
        out=base["outcomes"]
        rows=choose_rows(out,base["family"],np.random.default_rng(31280+j))
        if not len(rows):
            continue
        z=np.load(ROOT/"branches"/name)
        assert z["model"]==digest(BASE) and z["source"]==digest(ROOT/"steps"/name)
        p=z["parent"]
        assert np.array_equal(np.unique(p),np.sort(rows))
        assert np.array_equal(z["prior"],out[p])
        x=z["x"]
        assert np.isfinite(x).all() and (x[:,:,:-8]==x[:,0:1,:-8]).all()
        labels=z["outcomes"]
        assert (labels[:,:,:3].sum(2)==1).all()
        data.append((x,1-labels[:,:,0],p+j*320,out[p,3]-z["tick"],1-out[p,0]))
    return [torch.from_numpy(np.concatenate(a)) for a in zip(*data)]


def original(parents):
    parts=[]
    for j,task in enumerate(TASKS):
        if not ((parents//320)==j).any():
            continue
        z=np.load(ROOT/"steps"/(task+"_train.npz"))
        ids=z["episode"]+320*j
        keep=np.isin(ids,parents.numpy())
        parts.append((z["x"][keep],z["y"][keep],ids[keep]))
    return [torch.from_numpy(np.concatenate(a)) for a in zip(*parts)]


def fit(x,y,rank,seed,base=None):
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(1118,64),nn.ReLU(),nn.Linear(64,1))
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    if base is not None:
        raw,labels=base
        x=raw[:,None]
        y=labels[:,None]
    mu=x.mean((0,1))
    sd=x.std((0,1)).clamp_min(.001)
    xx=((x-mu)/sd).clamp(-10,10)
    for epoch in range(20):
        for ix in torch.randperm(len(y)).split(512 if base is not None else 64):
            s=net(xx[ix]).squeeze(-1)
            label=y[ix].float()
            loss=F.binary_cross_entropy_with_logits(s,label)
            mask=label[:,:,None]>label[:,None,:]
            if rank and mask.any():
                loss=loss+F.softplus(s[:,None,:]-s[:,:,None])[mask].mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval(),mu,sd


def measure(y,s,parent):
    mask=y[:,:,None]>y[:,None,:]
    d=s[:,:,None]-s[:,None,:]
    count=mask.sum((1,2))
    mixed=count>0
    auc=(((d>0).float()+.5*(d==0))*mask).sum((1,2))/count.clamp_min(1)
    q=exponential(s.sigmoid())
    delta=(y*(q-1/8)).sum(1)
    result=dict(mixed=int(mixed.sum()),mixed_parents=int(parent[mixed].unique().numel()),
                mean_pool_auc=float(auc[mixed].mean()) if mixed.any() else None,
                uniform=float(y.float().mean()),exp36=float((y*q).sum(1).mean()),
                delta=float(delta.mean()))
    return result


def main():
    x,y,p,remain,failed=read()
    parents=p.unique()
    assert len(parents)==166
    fold_of=parents[torch.randperm(len(parents),generator=torch.Generator().manual_seed(837))]
    folds=fold_of.tensor_split(5)
    report=dict(pools=len(x),parents=len(parents),branches=y.numel(),failures=int(y.sum()))
    raw,label,origin=original(parents)
    assert torch.equal(origin.unique(),parents)
    report["parent_steps"]=len(raw)
    for name in ("original","bce","bce_rank"):
        rank=name=="bce_rank"
        scores=torch.full(y.shape,float("nan"))
        for i,val in enumerate(folds):
            hold=torch.isin(p,val)
            keep=~torch.isin(origin,val)
            base=(raw[keep],label[keep]) if name=="original" else None
            net,mu,sd=fit(x[~hold],y[~hold],rank,823+i,base)
            with torch.no_grad():
                scores[hold]=net(((x[hold]-mu)/sd).clamp(-10,10)).squeeze(-1)
        assert scores.isfinite().all()
        report[name]=measure(y,scores,p)
        for key,keep in dict(terminal=remain==1,earlier=remain>1,prior_success=failed==0,
                             prior_failure=failed==1).items():
            report[name][key]=measure(y[keep],scores[keep],p[keep])
        if name=="original":
            continue
        net,mu,sd=fit(x,y,rank,900)
        torch.save(dict(model=net.state_dict(),mu=mu,sd=sd,nominal=digest(BASE)),ROOT/(name+"_branch.pt"))
    print(report,flush=True)
    Path("branch_results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
