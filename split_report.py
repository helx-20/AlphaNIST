"""Summarize fixed-budget simulation by independent group, never by sibling."""
import json
from pathlib import Path
import numpy as np
from frozen_rollout import ROOT, BASE, TASKS, digest
from split_sim import GROUPS, WIDTH


def read(arm,folder="ensemble",seed_base=701820,large=False,reset_risk=False):
    results=[]
    for j,task in enumerate(TASKS):
        z=np.load(ROOT/folder/f"{task}_{arm}.npz")
        assert z["seed"]==seed_base+j and z["model"]==digest(BASE)
        bank=Path("shards/data")/str(640+j)/(task+"_diag.npz") if large else ROOT/"extra"/(task+"_train.npz")
        assert z["bank"]==digest(bank)
        checkpoint="scale_400000_731.pt" if large else "state_only.pt"
        if reset_risk:
            assert large
            checkpoint="loss_curve/800000_731.pt"
        assert z["net"]==digest(ROOT/checkpoint)
        assert z["width"]==WIDTH and z["horizon"]==375
        assert z["ess"].shape==(375,GROUPS)
        events=z["events"]
        coins=np.random.default_rng(int(z["seed"])+200).random((375,GROUPS,2))
        attempts=(coins[:,:,0]<.35).sum(0) if arm=="we" else np.zeros(GROUPS)
        assert (z["splits"]<=attempts).all()
        by_group=[]
        for i in range(GROUPS):
            block=events[events[:,0]==i]
            _,parent,first,w,success,safety,timeout,unstable,length,tick=block.T
            assert (parent.astype(int)//WIDTH%GROUPS==i).all()
            assert np.array_equal(first,parent<GROUPS*WIDTH)
            assert np.array_equal(tick+1-length,parent.astype(int)//(GROUPS*WIDTH))
            assert np.allclose(first@w,WIDTH) and w.min()>=.25 and w.max()<=2
            if arm=="plain":
                assert (w==1).all() and z["splits"][i]==0
            fail=1-success
            by_group.append(dict(first_fail=float(first@fail),first_done=float(first.sum()),
                                 first_weighted=float((first*w)@fail),completed=len(w),
                                 weighted_completed=float(w.sum()),failed=int(fail.sum()),
                                 weighted_fail=float(w@fail),safety=int(safety.sum()),timeout=int(timeout.sum()),unstable=int(unstable.sum()),
                                 distinct_failed_starts=len(np.unique(parent[fail>0])),
                                 distinct_completed_starts=len(np.unique(parent)),
                                 attempts=int(attempts[i]),splits=int(z["splits"][i]),mean_ess_fraction=float(z["ess"][:,i].mean())))
        results.append(by_group)
    return {k:np.array([[group[k] for group in task] for task in results]) for k in results[0][0]}


def describe(x):
    out={k:float(a.sum()) for k,a in x.items() if k!="mean_ess_fraction"}
    groups=x["first_fail"].size
    out.update(steps=WIDTH*groups*375,roots=WIDTH*groups,
               mean_ess_fraction=float(x["mean_ess_fraction"].mean()))
    out.update(first_failure_estimate=out["first_weighted"]/out["roots"],
               weighted_failures_per_10k=10000*out["weighted_fail"]/out["steps"],
               raw_failures_per_10k=10000*out["failed"]/out["steps"])
    return out


def paired(a,b):
    # Keep task strata fixed. Groups, not transitions, are the resampling units.
    rng=np.random.default_rng(339)
    n=a["first_fail"].shape[1]
    idx=rng.integers(n,size=(10000,len(TASKS),n))
    rows=np.arange(len(TASKS))[None,:,None]
    result={}
    for k,scale in [("first_weighted",1/WIDTH),("weighted_fail",1e4/(375*WIDTH)),
                    ("failed",1e4/(375*WIDTH)),("distinct_failed_starts",1e4/(375*WIDTH))]:
        x,y=a[k]*scale,b[k]*scale
        v0=x.var(axis=1,ddof=1).mean()
        v1=y.var(axis=1,ddof=1).mean()
        d=(y-x)[rows,idx].mean((1,2))
        result[k]=dict(delta=float((y-x).mean()),paired_bootstrap95=np.quantile(d,[.025,.975]).tolist(),
                       variance_ratio=float(v1/v0) if v0>0 else None)
    return result


if __name__=="__main__":
    a,b=read("plain"),read("we")
    result=dict(plain=describe(a),split=describe(b),paired=paired(a,b))
    print(result)
    Path("split_results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
