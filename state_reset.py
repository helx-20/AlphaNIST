"""Use every live frame for supervision but sample only original reset entries."""
import json
from pathlib import Path
import torch
import numpy as np
from step_model import StepRisk, read_split, NEG_KEEP, metrics
from frozen_rollout import BASE, ROOT, TASKS, digest, verify
from warm import WarmTrainer, parse


def distribution(c,beta=3.,floor=.2):
    assert np.isfinite(c).all() and c.ndim==1
    a=np.exp(beta*(c.astype(float)-c.max()))
    q=floor/len(c)+(1-floor)*a/a.sum()
    assert np.isclose(q.sum(),1) and q.min()>=floor/len(c)
    return q


def train_fold(x,y,keep,seed):
    torch.manual_seed(seed)
    net=StepRisk(1110).cuda()
    subset=x[keep]
    net.mu.copy_(subset.mean(0))
    net.sd.copy_(subset.std(0).clamp_min(.001))
    del subset
    pos=torch.where(keep & (y==1))[0]
    neg=torch.where(keep & (y==0))[0]
    opt=torch.optim.Adam(net.parameters(),lr=.0005)
    for _ in range(20):
        ids=torch.cat((pos,neg[torch.rand(len(neg),device="cuda")<NEG_KEEP]))
        for b in ids[torch.randperm(len(ids),device="cuda")].split(256):
            loss=torch.nn.functional.cross_entropy(net(x[b]),y[b])
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval().requires_grad_(False)


def fit():
    assert str(ROOT)=="frozen317"
    verify(BASE)
    data,target,ep,t=read_split("train")
    x=torch.as_tensor(data[:,:1110],device="cuda")
    y=torch.as_tensor(target,device="cuda",dtype=torch.long)
    first=np.flatnonzero(t==0)
    first=first[np.argsort(ep[first])]
    assert np.array_equal(ep[first],np.arange(6400))
    raw=np.full(6400,np.nan)
    fold=np.random.default_rng(864).permutation(6400)%5
    for i in range(5):
        ids=np.flatnonzero(fold==i)
        net=train_fold(x,y,torch.as_tensor(fold[ep]!=i,device="cuda"),731+i)
        raw[ids]=net(x[first[ids]]).softmax(1)[:,1].cpu().numpy()
    q=distribution(raw)
    np.savez(ROOT/"state_q.npz",q=q,score=raw,fold=fold,model=digest(BASE),
             banks=[digest(ROOT/"banks"/(task+"_train.npz")) for task in TASKS])
    report=dict(first_train_oof=metrics(target[first],raw*.01/(1-raw+.01*raw)),
                ess_fraction=float(6400**2/np.sum(1/q)),max_ratio=float(1/(6400*q.min())),
                max_relative_mass=float(6400*q.max()),q_sha=digest(ROOT/"state_q.npz"))
    net=train_fold(x,y,torch.ones_like(y,dtype=torch.bool),731)
    torch.save(net.state_dict(),ROOT/"state_only.pt")
    ev,ey,ee,et=read_split("eval")
    ids=et==0
    report["first_eval"]=metrics(ey[ids],net.score(torch.as_tensor(ev[ids,:1110],device="cuda")).cpu().numpy())
    Path("state_metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)


class StateTrainer(WarmTrainer):
    def _maybe_resume(self):
        super()._maybe_resume()
        path=ROOT/"state_q.npz"
        z=np.load(path)
        assert z["model"]==digest(BASE)
        assert z["banks"].tolist()==[digest(ROOT/"banks"/(task+"_train.npz")) for task in TASKS]
        q=distribution(z["score"])
        assert np.array_equal(q,z["q"]) and len(q)==self.sampler.M==6400
        self.sampler.q=q
        self.sampler.fixed=True
        self.args.update(reset_proposal="state_only_oof",q_sha=digest(path),reset_beta=3.)
        (self.run/"config.json").write_text(json.dumps(self.args,indent=2))


if __name__=="__main__":
    run=Path("runs/warm-state")
    if run.exists():
        raise FileExistsError(run)
    fit()
    args=parse(["--run-dir",str(run),"--sampler","risk_iw","--tasks","all20",
                "--bank-dir",str((ROOT/"banks").resolve()),"--full-clock","--device","cuda",
                "--nthread","36","--lr","1e-5","--action-rate-start","0","--envs","256",
                "--iters","40","--no-eval","--save-every","10","--keep-every","20"])
    tr=StateTrainer(args)
    try:
        assert not hasattr(tr,"action_choice")
        tr.train()
    finally:
        tr.env.close()
