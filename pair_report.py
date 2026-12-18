"""Descriptive split-pair statistics, one pair per active reset per tick."""
import json
from pathlib import Path
import numpy as np
from pair_suffix import TICKS
from frozen_rollout import BASE,ROOT,TASKS,digest


def summarize(out,gaps):
    n=len(out)
    a,b=out[:,0],out[:,1]
    diff=a[:,0]!=b[:,0]
    cause=a[:,:3].argmax(1)!=b[:,:3].argmax(1)
    assert np.isin(out[:,:,:3],[0,1]).all() and (out[:,:,:3].sum(2)==1).all()
    result=dict(pairs=n,discordant=int(diff.sum()),prob=float(diff.mean()),
                success_safety=int((diff&(a[:,1]+b[:,1]>0)).sum()),
                success_timeout=int((diff&(a[:,2]+b[:,2]>0)).sum()),
                different_cause=int(cause.sum()),both_fail=int(((a[:,0]+b[:,0])==0).sum()),
                both_succeed=int(((a[:,0]+b[:,0])==2).sum()),
                different_length=int((a[:,3]!=b[:,3]).sum()),
                raw_diff=int((gaps[:,0]>0).sum()),target_diff=int((gaps[:,1]>0).sum()),
                median_max_joint_rad=float(np.median(gaps[:,1])),grip_diff=int(gaps[:,2].sum()))
    assert result["success_safety"]+result["success_timeout"]==result["discordant"]
    for k,col in ((1,3),(5,4)):
        z=gaps[:,col]
        z=z[np.isfinite(z)]
        result[f"tcp{k}"]=dict(both_active=len(z),median_mm=float(np.median(z)),
                               gt1mm=int((z>1).sum()),gt10mm=int((z>10).sum()))
    return result


def main():
    model=digest(BASE)
    risk=digest(ROOT/"scale_400000_731.pt")
    report=[]
    for i,t in enumerate(TICKS):
        groups=[]
        for j,task in enumerate(TASKS):
            idx=20*i+j
            with np.load(ROOT/"pairs"/f"{idx}.npz") as z:
                assert z["task"]==task and z["tick"]==t
                assert z["seed"]==71000000+j and z["child_seed"]==72000000+idx
                assert z["model"]==model and z["risk"]==risk
                r=z["rows"]
                assert np.all(np.diff(r)>0) and np.all((0<=r)&(r<1000))
                if t==0:
                    assert len(r)==1000
                assert len(r)==len(z["out"])==len(z["gaps"])==len(z["score"])
                assert ((z["out"][:,:,3]>t)&(z["out"][:,:,3]<=375)).all()
                for k,col in ((1,3),(5,4)):
                    assert np.array_equal(np.isfinite(z["gaps"][:,col]),(z["out"][:,:,3]>t+k).all(1))
                groups.append((z["out"],z["gaps"],z["score"]))
        o,g,s=map(np.concatenate,zip(*groups))
        k=len(o)//10
        top=np.argsort(-s,kind="stable")[:k]
        row=dict(tick=t,all=summarize(o,g),top10=summarize(o[top],g[top]))
        print(row,flush=True)
        report.append(row)
    Path("pair_results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
