"""Compare fixed state classifiers on the same 20k independent diagnostic episodes."""
import json
from pathlib import Path
import numpy as np
import torch
from frozen_rollout import BASE, ROOT, TASKS, TorchPolicy, digest, verify
from step_model import StepRisk, read_split, NEG_KEEP, metrics
from split_curve import expanded

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def read_shards(records,clean=False):
    n=sum(r["steps"] for r in records)
    x=torch.empty((n,171))
    task=torch.empty(n,dtype=torch.long)
    labels,ticks,remain,episodes=[],[],[],[]
    offset=start=0
    for r in records:
        path=(Path("shards/clean")/f"{r['idx']}.npz" if clean else Path("shards/data")/str(r["idx"])/"steps.npz")
        assert digest(path)==r["sha256"]
        with np.load(path) as z:
            e,t,o=z["episode"].astype(int),z["tick"],z["out"]
            assert len(e)==r["steps"] and z["task"]==TASKS[r["idx"]%20]
            x[start:start+len(e)]=torch.from_numpy(z["x"])
            task[start:start+len(e)]=r["idx"]%20
            episodes.append(e+offset)
            labels.append(1-o[e,0])
            ticks.append(t)
            remain.append(o[e,3]-t)
            offset+=len(o)
            start+=len(e)
    return x,task,*(np.concatenate(a) for a in (labels,ticks,remain,episodes))


def features(pts,x,j):
    p,r,a,b,f,h=x.to(DEVICE).split([3,9,3,4,2,150],1)
    return torch.cat([pts(j.to(DEVICE),p,r.reshape(-1,3,3),a,b,f),h],1)


def moments(base,x,j,pts):
    s=torch.zeros(1110,device=DEVICE,dtype=torch.float64)
    ss=torch.zeros_like(s)
    def add(b):
        s.add_(b.sum(0,dtype=torch.float64))
        ss.add_(b.double().square().sum(0))
    for b in base.split(8192):
        add(b.to(DEVICE))
    if len(x):
        for u,v in zip(x.split(8192),j.split(8192)):
            add(features(pts,u,v))
    n=len(base)+len(x)
    return (s/n).float(),((ss-s.square()/n)/(n-1)).clamp_min(1e-6).sqrt().float()


def train(base,x,j,y,pts,stats,seed,epochs=20,observer=None):
    torch.manual_seed(seed)
    net=StepRisk(1110).to(DEVICE)
    net.mu.copy_(stats[0])
    net.sd.copy_(stats[1])
    opt=torch.optim.Adam(net.parameters(),lr=.0005)
    pos,neg=torch.where(y==1)[0],torch.where(y==0)[0]
    assert len(y)==len(base)+len(x)
    import itertools
    for epoch in (range(epochs) if epochs is not None else itertools.count()):
        total=0.0
        updates=0
        ids=torch.cat([pos,neg[torch.rand(len(neg))<NEG_KEEP]])
        ids=ids[torch.randperm(len(ids))]
        for block in ids.split(8192):
            old=block<len(base)
            buf=torch.empty((len(block),1110),device=DEVICE)
            buf[old.to(DEVICE)]=base[block[old]].to(DEVICE)
            k=block[~old]-len(base)
            if len(k):
                buf[(~old).to(DEVICE)]=features(pts,x[k],j[k])
            for b,t in zip(buf.split(256),y[block].to(DEVICE).split(256)):
                loss=torch.nn.functional.cross_entropy(net(b),t)
                opt.zero_grad()
                loss.backward()
                opt.step()
                if observer is not None:
                    total+=loss.item()*len(b)
                    updates+=1
        if observer is not None and observer(epoch+1,net,total/len(ids),updates,len(ids)):
            break
    return net.eval().requires_grad_(False)


def main():
    assert str(ROOT)=="frozen317"
    verify(BASE)
    rec=sorted(json.loads(Path("scale_manifest.json").read_text()),key=lambda r:r["idx"])
    assert [r["idx"] for r in rec]==list(range(660))
    assert all(r["split"]==("train" if r["idx"]<640 else "diag") for r in rec)
    torch.backends.cuda.matmul.allow_tf32=False
    policy=TorchPolicy(BASE,TASKS)
    assert policy.remap.tolist()==list(range(20))
    pts=policy.pts.to(DEVICE)
    a,y,e,t=read_split("train")
    b,z,f,u=expanded()
    base=torch.from_numpy(np.concatenate([a[:,:1110],b]))
    y0=np.concatenate([y,z])
    assert len(np.unique(np.concatenate([e,f])))==12800
    del a,b
    x,j,y,_,_,ep=read_shards(rec[:640])
    assert len(np.unique(ep))==387200
    v,w,vy,vt,left,ve=read_shards(rec[640:])
    assert len(np.unique(ve))==20000
    masks=dict(all=np.ones(len(v),bool),first=vt==0,early=(vt>0)&(left>10),last10=left<=10)
    results=[]
    for n in (0,len(x)):
        stats=moments(base,x[:n],j[:n],pts)
        labels=torch.from_numpy(np.concatenate([y0,y[:n]])).long()
        size=400000 if n else 12800
        for seed in (731,732,733):
            net=train(base,x[:n],j[:n],labels,pts,stats,seed)
            p=torch.cat([net.score(features(pts,r,s)) for r,s in zip(v.split(8192),w.split(8192))]).cpu().numpy()
            assert np.isfinite(p).all()
            name=ROOT/f"scale_{size}_{seed}"
            torch.save(dict(model=net.state_dict(),seed=seed,episodes=size,neg_keep=NEG_KEEP,
                            nominal=digest(BASE),manifest=digest(Path("scale_manifest.json"))),name.with_suffix(".pt"))
            np.savez(name.with_suffix(".npz"),score=p,label=vy,episode=ve,tick=vt,left=left)
            row=dict(episodes=size,seed=seed,held_out={k:metrics(vy[m],p[m]) for k,m in masks.items()})
            results.append(row)
            print(row,flush=True)
    Path("scale_results.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
