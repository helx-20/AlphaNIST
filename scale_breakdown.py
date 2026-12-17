"""Rescore the former diagnostic set with the same models and separate terminal causes."""
import json
import numpy as np
import torch
from step_model import StepRisk, read_split, infer, auc
from frozen_rollout import ROOT,TASKS,digest,BASE
from pathlib import Path


def episode_auc(y,p,e):
    # Weighted Mann-Whitney, each step gets 1/episode length. Ties count half.
    order=p.argsort()
    v=p[order]
    a=y[order]
    w=1./np.bincount(e)[e[order]]
    start=np.r_[0,np.flatnonzero(v[1:]!=v[:-1])+1]
    neg=np.add.reduceat(w*(1-a),start)
    pos=np.add.reduceat(w*a,start)
    return float(pos@(neg.cumsum()-.5*neg)/(pos.sum()*neg.sum()))


def stats(out,y,p,e,t):
    assert np.array_equal(1-out[e,0],y)
    assert np.array_equal(np.bincount(e),out[:,3])
    early=(t>0)&(out[e,3]-t>10)
    res=dict(all=auc(y,p),episode_equal=episode_auc(y,p,e),early=auc(y[early],p[early]),
             first=auc(y[t==0],p[t==0]))
    for c,name in [(1,"safety"),(2,"timeout")]:
        pos=out[e,c]==1
        m=(y==0)|pos
        res[name]=dict(episodes=int(out[:,c].sum()),steps=int(pos.sum()),auc=auc(y[m],p[m]))
    return res


def main():
    torch.set_num_threads(4)
    x,y,e,t=read_split("eval")
    x=torch.from_numpy(x[:,:1110])
    old=np.concatenate([np.load(ROOT/"base"/f"{task}_eval.npz")["outcomes"] for task in TASKS])
    paths=[Path("shards/data")/str(i)/"steps.npz" for i in range(640,660)]
    manifest=json.loads(Path("scale_manifest.json").read_text())
    manifest={r["idx"]:r for r in manifest}
    assert sorted(manifest)==list(range(660))
    assert all(digest(path)==manifest[i]["sha256"] for i,path in enumerate(paths,640))
    new=np.concatenate([np.load(path)["out"] for path in paths])
    rows=[]
    for n in (12800,400000):
        for seed in (731,732,733):
            path=ROOT/f"scale_{n}_{seed}"
            model=torch.load(path.with_suffix(".pt"),map_location="cpu",weights_only=True)
            assert model["nominal"]==digest(BASE) and model["manifest"]==digest(Path("scale_manifest.json"))
            assert model["episodes"]==n and model["seed"]==seed
            net=StepRisk(1110)
            net.load_state_dict(model["model"])
            p=infer(net.eval(),x)
            with np.load(path.with_suffix(".npz")) as z:
                fields=[z[k] for k in ("label","score","episode","tick")]
            row=dict(size=n,seed=seed,old=stats(old,y,p,e,t),new=stats(new,*fields))
            print(row,flush=True)
            rows.append(row)
    Path("scale_breakdown.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
