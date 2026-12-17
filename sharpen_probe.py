"""Training observations only. Compare expected importance dispersion given each pool."""
import json
from pathlib import Path
import torch
import numpy as np
from action_choice import load_net, probabilities
from step_model import read_split
from frozen_rollout import BASE, TASKS, TorchPolicy


@torch.inference_mode()
def main():
    net,tau=load_net("cuda")
    policy=TorchPolicy(BASE,TASKS,"cuda").model
    x,_,e,t=read_split("train")
    torch.manual_seed(216)
    pools=[]
    for b in torch.as_tensor(x,device="cuda").split(1024):
        obs=b[:,:-8]
        act=policy.dist(obs[:,:960],obs[:,960:]).sample((8,)).transpose(0,1)
        logits=net(torch.cat([obs[:,None].expand(-1,8,-1),act],-1))
        pools.append((logits[:,:,1]-logits[:,:,0]).cpu())
    z=torch.cat(pools)
    c=(z+np.log(.01)).sigmoid()
    res={}
    def record(name,score,threshold,q):
        valid=(score.amax(1).numpy()>threshold)&(t>0)
        first=np.full(e.max()+1,10000)
        np.minimum.at(first,e[valid],t[valid])
        take=valid&(first[e]==t)
        q=q[take]
        res[name]=dict(episodes=len(q))
        if len(q):
            res[name].update(median_peak=float((8*q.amax(1)).median()),
                             conditional_ess=float(64/(1/q).sum(1).mean()),
                             max_ratio=float(1/(8*q.min())))
    record("current",c,tau,probabilities(c))
    for label,s in (("corrected",c),("raw",z.sigmoid())):
        record(label,s,.5,.01/8+.99*(3*s).softmax(1))
    for beta in (12,24,36,48,60):
        record("exp"+str(beta),c,tau,.2/8+.8*(beta*z.sigmoid()).softmax(1))
    for beta in (3,6,9,12):
        record("odds"+str(beta),c,tau,.2/8+.8*(beta*z).softmax(1))
    print(res)
    Path("sharpen_probe.json").write_text(json.dumps(res,indent=2)+"\n")


if __name__=="__main__":
    main()
