"""Measure sensitivity to in-policy action noise, without labeling counterfactuals."""
import json
from pathlib import Path
import numpy as np
import torch
from action_choice import load_net, probabilities
from step_model import read_split, auc
from frozen_rollout import BASE, TASKS, TorchPolicy


@torch.inference_mode()
def main():
    device="cuda"
    net,tau=load_net(device)
    model=TorchPolicy(BASE,TASKS,device).model
    x,y,e,t=read_split("eval")
    torch.manual_seed(216)
    out=[]
    for block in torch.as_tensor(x,device=device).split(1024):
        obs=block[:,:-8]
        dist=model.dist(obs[:,:960],obs[:,960:])
        alt=dist.sample((8,)).transpose(0,1)
        pred=net.score(torch.cat((obs[:,None].expand(-1,8,-1),alt),-1))
        actual=net.score(block)
        q=probabilities(pred)
        out.append(torch.stack([actual,pred.mean(1),pred.amax(1)-pred.amin(1),
                                (pred.amax(1)>=tau).float(),q.amax(1),
                                (pred<actual[:,None]).float().mean(1)],dim=1).cpu().numpy())
    a,m,gap,active,qmax,rank=np.concatenate(out).T
    first=np.full(e.max()+1,10000)
    mask=(active>0)&(t>0)
    np.minimum.at(first,e[mask],t[mask])
    hit=first<10000
    res=dict(actual_auc=auc(y,a),mean_over_8_auc=auc(y,m),
             eligible_episodes=int(hit.sum()),total_episodes=len(hit),
             first_eligible_tick_median=float(np.median(first[hit])),
             actual_rank_in_failed_steps=float(rank[y==1].mean()),
             actual_rank_in_successful_steps=float(rank[y==0].mean()),
             gap_median=float(np.median(gap)),gap_p95=float(np.quantile(gap,.95)),
             pool_above_threshold_fraction=float(active.mean()),
             mean_max_q_above_threshold=float(qmax[active>0].mean()))
    print(res)
    Path("step_probe.json").write_text(json.dumps(res,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
