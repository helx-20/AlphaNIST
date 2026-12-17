"""Control for optimizer step count in the state-only learning curve."""
from pathlib import Path
import json
import torch
import numpy as np
from split_curve import expanded
from curve_interval import intervals
from step_model import read_split, StepRisk, NEG_KEEP, infer, metrics
from frozen_rollout import BASE, verify

UPDATES=600


def fit(x,y,seed):
    torch.manual_seed(seed)
    net=StepRisk(1110).cuda()
    net.mu.copy_(x.mean(0))
    net.sd.copy_(x.std(0).clamp_min(.001))
    pos=torch.where(y==1)[0]
    neg=torch.where(y==0)[0]
    opt=torch.optim.Adam(net.parameters(),lr=.0005)
    ids=torch.empty(0,device="cuda",dtype=torch.long)
    while len(ids)<UPDATES*256:
        fresh=torch.cat((pos,neg[torch.rand(len(neg),device="cuda")<NEG_KEEP]))
        ids=torch.cat((ids,fresh[torch.randperm(len(fresh),device="cuda")]))
    assert len(pos.unique())==len(ids[:UPDATES*256][y[ids[:UPDATES*256]]==1].unique())
    for b in ids[:UPDATES*256].split(256):
        loss=torch.nn.functional.cross_entropy(net(x[b]),y[b])
        opt.zero_grad(); loss.backward(); opt.step()
    return net.eval().requires_grad_(False)


def main():
    verify(BASE)
    x,y,e,t=read_split("train")
    x,y,e,t=[np.concatenate(v) for v in zip((x[:,:1110],y,e,t),expanded())]
    ev,ey,ee,et=read_split("eval")
    ev=torch.as_tensor(ev[:,:1110],device="cuda")
    data=torch.as_tensor(x,device="cuda")
    target=torch.as_tensor(y,device="cuda",dtype=torch.long)
    remain=np.bincount(ee)[ee]-et
    early=(et>0)&(remain>10)
    results=[]
    predictions={6400:[],12800:[]}
    for seed in (731,732,733):
        for n in (6400,12800):
            keep=torch.as_tensor(e<n,device="cuda")
            net=fit(data[keep],target[keep],seed)
            pred=infer(net,ev)
            predictions[n].append(pred)
            results.append(dict(episodes=n,seed=seed,updates=UPDATES,
                                all=metrics(ey,pred),early=metrics(ey[early],pred[early])))
            print(seed,n,results[-1]["all"]["auc"],flush=True)
    summary={}
    for name,mask in dict(all=np.ones(len(ee),bool),early=early,first=et==0).items():
        summary[name]=intervals(ey[mask],ee[mask],{n:[p[mask] for p in preds] for n,preds in predictions.items()})
    print(summary,flush=True)
    Path("curve_interval.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    Path("split_budget.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    main()
