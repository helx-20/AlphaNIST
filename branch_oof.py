"""Out-of-fold full step baseline plus conditional parent bootstrap."""
import json
from pathlib import Path
import numpy as np
import torch
from branch_fit import read, fit, measure
from step_model import StepRisk, read_split, NEG_KEEP
from frozen_rollout import ROOT


def full_step(data,target,train,xx,seed):
    torch.manual_seed(seed)
    net=StepRisk().cuda()
    sample=data[train]
    net.mu.copy_(sample.mean(0))
    net.sd.copy_(sample.std(0).clamp_min(.001))
    del sample
    opt=torch.optim.Adam(net.parameters(),lr=.0005)
    pos=torch.where(train&(target==1))[0]
    neg=torch.where(train&(target==0))[0]
    for epoch in range(20):
        sub=neg[torch.rand(len(neg),device="cuda")<NEG_KEEP]
        ids=torch.cat((pos,sub))
        for b in ids[torch.randperm(len(ids),device="cuda")].split(256):
            loss=torch.nn.functional.cross_entropy(net(data[b]),target[b])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        out=net.eval()(xx.cuda())
        return (out[:,:,1]-out[:,:,0]).cpu()


def intervals(y,s,p):
    valid=y[:,:,None]>y[:,None,:]
    d=s[:,:,None]-s[:,None,:]
    n=valid.sum((1,2))
    mixed=n>0
    area=(((d>0).float()+.5*(d==0))*valid).sum((1,2))/n.clamp_min(1)
    ids=p.unique(return_inverse=True)[1].numpy()
    totals=np.bincount(ids,weights=area.numpy())
    counts=np.bincount(ids,weights=mixed.numpy())
    idx=np.random.default_rng(918).integers(len(counts),size=(10000,len(counts)))
    return totals[idx].sum(1)/counts[idx].sum(1)


def ci(x):
    return np.quantile(x,[.025,.975]).tolist()


def main():
    x,y,p,remain,failed=read()
    parents=p.unique()
    folds=parents[torch.randperm(len(parents),generator=torch.Generator().manual_seed(837))].tensor_split(5)
    data,target,ep,_=read_split("train")
    assert np.array_equal(np.bincount(ep)>0,np.ones(6400,bool))
    data=torch.as_tensor(data,device="cuda")
    target=torch.as_tensor(target,dtype=torch.long,device="cuda")
    report={}
    for name in ("full_step","branch_bce","branch_rank"):
        s=torch.full(y.shape,float("nan"))
        for i,val in enumerate(folds):
            hold=torch.isin(p,val)
            if name=="full_step":
                mask=torch.as_tensor(~np.isin(ep,val.numpy()),device="cuda")
                s[hold]=full_step(data,target,mask,x[hold],823+i)
            else:
                net,mu,sd=fit(x[~hold],y[~hold],name=="branch_rank",823+i)
                with torch.no_grad():
                    s[hold]=net(((x[hold]-mu)/sd).clamp(-10,10)).squeeze(-1)
        assert s.isfinite().all()
        r=measure(y,s,p)
        draws=intervals(y,s,p)
        if name=="full_step":
            reference=draws
        r.update(auc_ci=ci(draws),auc_gain_vs_full_step_ci=ci(draws-reference))
        print(name,r,flush=True)
        report[name]=r
    Path("branch_comparison.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
