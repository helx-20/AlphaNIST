"""Predict first-terminal failure from current observation and proposed action."""
import json
import numpy as np
import torch
from torch import nn
from scipy.stats import rankdata
from frozen_rollout import ROOT, BASE, TASKS, digest

NEG_KEEP = .01


class StepRisk(nn.Module):
    def __init__(self, dim=1118):
        super().__init__()
        self.register_buffer("mu", torch.zeros(dim))
        self.register_buffer("sd", torch.ones(dim))
        self.net = nn.Sequential(nn.Linear(dim,256),nn.ReLU(),nn.Linear(256,256),nn.ReLU(),nn.Linear(256,2))

    def forward(self,x):
        return self.net(((x-self.mu)/self.sd).clamp(-10,10))

    def score(self,x):
        z = self(x)
        # Undo the sampling odds shift. Calibration on unseen trajectories is not guaranteed.
        return torch.sigmoid(z[...,1]-z[...,0]+np.log(NEG_KEEP))


def read_split(split):
    features, labels, episodes, ticks = [], [], [], []
    offset = 0
    sha = digest(BASE)
    for task in TASKS:
        name = f"{task}_{split}.npz"
        with np.load(ROOT/"steps"/name) as z:
            x,y,e,t,o = (z[k] for k in ("x","y","episode","step","outcomes"))
            assert z["model"] == sha and z["bank"] == digest(ROOT/"banks"/name)
            assert np.array_equal(o,np.load(ROOT/"base"/name)["outcomes"])
            assert np.array_equal(y,1-o[e,0])
            assert np.array_equal(np.bincount(e),o[:,3])
            assert np.unique(e*375+t).size == len(y) and (t>=0).all() and (t<o[e,3]).all()
            features.append(x); labels.append(y); episodes.append(offset+e); ticks.append(t)
            offset += len(o)
    return tuple(np.concatenate(v) for v in (features,labels,episodes,ticks))


def auc(y,p):
    n = int(y.sum())
    return float((rankdata(p)[y==1].sum()-n*(n+1)/2)/(n*(len(y)-n))) if 0<n<len(y) else None


def metrics(y,p):
    return dict(steps=len(y), positive_steps=int(y.sum()), auc=auc(y,p),
                brier=float(np.mean((p.astype(float)-y)**2)), prevalence=float(y.mean()))


@torch.no_grad()
def infer(net,x):
    return torch.cat([net.score(b) for b in x.split(4096)]).cpu().numpy()


def fit():
    assert str(ROOT)=="frozen317"
    torch.manual_seed(731)
    x,y,e,t=read_split("train")
    assert len(np.unique(e))==6400 and len(np.unique(e[y==1]))==83
    dev="cuda" if torch.cuda.is_available() else "cpu"
    net=StepRisk().to(dev)
    data=torch.as_tensor(x, device=dev)
    target=torch.as_tensor(y.astype(np.int64),device=dev)
    net.mu.copy_(data.mean(0))
    net.sd.copy_(data.std(0).clamp_min(.001))
    opt=torch.optim.Adam(net.parameters(),lr=.0005)
    pos=torch.where(target==1)[0]
    neg=torch.where(target==0)[0]
    for epoch in range(20):
        # Retain every positive on each pass. Refresh the negative subset independently.
        keep=neg[torch.rand(len(neg),device=dev)<NEG_KEEP]
        ids=torch.cat([pos,keep])
        for b in ids[torch.randperm(len(ids),device=dev)].split(256):
            loss=nn.functional.cross_entropy(net(data[b]),target[b])
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    tr=infer(net,data)
    threshold=float(np.quantile(tr,.90))
    ck=dict(model=net.state_dict(),threshold=threshold,nominal=digest(BASE),neg_keep=NEG_KEEP,
            train_hashes=[digest(ROOT/"steps"/f"{task}_train.npz") for task in TASKS])
    torch.save(ck,ROOT/"step.pt")
    ev,ey,ee,et=read_split("eval")
    assert len(np.unique(ee))==3200 and len(np.unique(ee[ey==1]))==39
    pred=infer(net,torch.as_tensor(ev,device=dev))
    report=dict(train=metrics(y,tr),eval=metrics(ey,pred),threshold=threshold,
                train_episodes=6400,eval_episodes=3200,positive_train_episodes=83,positive_eval_episodes=39)
    final=np.bincount(ee)[ee]-et-1
    for key,mask in [("first",et==0),("terminal",final==0),("at_least_10_steps_before_end",final>=10)]:
        report[key]=metrics(ey[mask],pred[mask])
    (ROOT/"step_metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report,flush=True)


if __name__=="__main__":
    fit()
