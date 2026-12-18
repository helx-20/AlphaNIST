"""Conditional paired uncertainty for the validation-stopped size comparison."""
import json
from pathlib import Path
import numpy as np
from frozen_rollout import ROOT, TASKS, digest
from scale_landmarks import analyze
from scale_interval import influence

SIZES=(49100,97500,194300,400000)


def equal_influence(y,p,e):
    # Weighted pair statistic. Each episode carries one unit of mass.
    order=p.argsort()
    a=y[order]
    w=1./np.bincount(e)[e[order]]
    groups=np.r_[0,np.flatnonzero(np.diff(p[order]))+1]
    pos=np.add.reduceat(w*a,groups)
    neg=np.add.reduceat(w*(1-a),groups)
    wins=(neg.cumsum()-.5*neg)/neg.sum()
    losses=1-(pos.cumsum()-.5*pos)/pos.sum()
    value=float(pos@wins/pos.sum())
    u=np.repeat((wins-value)/pos.sum(),np.diff(np.r_[groups,len(y)]))
    v=np.repeat((losses-value)/neg.sum(),np.diff(np.r_[groups,len(y)]))
    return value,np.bincount(e[order],weights=w*np.where(a,u,v),minlength=int(e.max()+1))


def main():
    sizes=(400000,800000)
    folder=ROOT/"clean_curve"
    records=json.loads(Path("clean_manifest.json").read_text())
    parts=[]
    cells=[]
    n=0
    for r in records:
        if r["split"]!="diag":
            continue
        idx=r["idx"]
        j=idx-640
        path=Path("shards/clean")/f"{idx}.npz"
        bank=Path("shards/data")/str(idx)/f"{TASKS[j]}_diag.npz"
        assert digest(path)==r["sha256"] and digest(bank)==r["bank"]
        with np.load(path) as z:
            parts.append((z["out"],z["episode"].astype(int)+n,z["tick"]))
            cells.append(j*5+np.load(bank)["family"][z["original"]])
        n+=r["n"]
    groups=np.concatenate(cells)
    assert len(groups)==n and np.bincount(groups).min()>1
    o,e,t=map(np.concatenate,zip(*parts))
    y=1-o[e,0]
    left=o[e,3]-t
    rows=[]
    weights={}
    for size in sizes:
        for seed in (731,732,733):
            name=folder/f"{size}_{seed}"
            row=json.loads(name.with_suffix(".json").read_text())
            assert row["size"]==size and row["seed"]==seed
            assert row["best_epoch"]==1+np.argmin([v["valid_ce"] for v in row["history"]])
            p=np.load(name.with_suffix(".npz"))["score"]
            assert len(p)==len(e) and np.isfinite(p).all()
            metrics={}
            weights[size,seed]={}
            for key,m in dict(all=t>=0,first=t==0,early=(t>0)&(left>10),safety=o[e,2]==0,
                              timeout=o[e,1]==0,equal=t>=0).items():
                val,w=equal_influence(y,p,e) if key=="equal" else influence(y[m],p[m],e[m],n)
                assert abs(w.sum())<1e-7
                metrics[key]=val
                weights[size,seed][key]=w
            assert abs(metrics["all"]-row["all_steps"]["auc"])<1e-9
            row["auc"]=metrics
            row["fixed"]={}
            for tick in [0,10,20,40]:
                m=t==tick
                row["fixed"][str(tick)]=analyze(p[m],y[m],groups[e[m]])
            rows.append(row)
    changes={}
    for key in rows[0]["auc"]:
        d=[b["auc"][key]-a["auc"][key] for a,b in zip(rows[-6:-3],rows[-3:])]
        w=np.mean([weights[sizes[-1],s][key]-weights[sizes[-2],s][key] for s in (731,732,733)],axis=0)
        se=float(np.sqrt(sum(len(u)*u.var(ddof=1) for u in (w[groups==g] for g in range(100)))))
        mu=float(np.mean(d))
        changes[key]=dict(delta=d,mean=mu,sd=float(np.std(d,ddof=1)),conditional95=[mu-1.96*se,mu+1.96*se])
    Path("clean_results.json").write_text(json.dumps(dict(rows=rows,changes=changes),indent=1,allow_nan=False)+"\n")
    print(changes,flush=True)


if __name__=="__main__":
    import sys
    main()
