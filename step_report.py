"""Compare the step specialist, actual closed-loop router, and nominal policy."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from paired import compare
from frozen_fit import dataset
from frozen_rollout import BASE, ROOT, TASKS, verify, digest


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--sharp",action="store_true")
    arm="sharp" if ap.parse_args().sharp else "step"
    train=Path("runs/warm-"+arm)
    ck=train/"model_000040.pt"
    zero=torch.load(train/"model_000000.pt",weights_only=True,map_location="cpu")["model"]
    original=verify(BASE)["model"]
    assert zero.keys()==original.keys() and all(torch.equal(zero[k],original[k]) for k in zero)
    rows=list(map(json.loads,(train/"log.jsonl").read_text().splitlines()))
    assert len(rows)==40 and rows[-1]["transitions"]==327680
    assert all(np.isfinite(r["kl"]) and r["iw_max"] <= 5.0001 for r in rows)
    _,tasks,_,ref=dataset("eval")
    report=dict(frozen=compare(ref,ref),steps=rows[-1]["transitions"],
                completed=sum(r["episodes"] for r in rows), choices=rows[-1]["choices"],
                mean_draw_ratio=rows[-1]["avg_choice_ratio"],mean_gap=rows[-1]["avg_gap"],
                min_ess_fraction=min(r["ess_frac"] for r in rows),policy_sha=digest(ck),
                step_sha=digest(ROOT/"step.pt"))
    assert 0 < report["choices"] <= report["completed"]+256
    if arm=="sharp":
        events=np.load(train/"choices.npy")
        assert events.shape==(1280,256,5)
        tick,env=np.where(events[:,:,1]>0)
        age,_,ratio,peak,index=events[tick,env].T
        assert len(tick)==report["choices"] and (age>=1).all() and (ratio<=5.0001).all()
        assert len(set(zip(env,tick-age)))==len(tick)
        assert np.isclose(ratio.mean(),report["mean_draw_ratio"])
        report["interventions"]=dict(cross_batch=int((age>tick%32).sum()),
            median_age=float(np.median(age)),median_peak=float(np.median(peak)),
            p90_age=float(np.quantile(age,.9)),max_weight=float(ratio.max()))
    for mode in (arm,arm+"_gate"):
        parts=[]; calls=[]
        for task in TASKS:
            name=task+"_eval.npz"
            base=np.load(ROOT/"base"/name)
            z=np.load(ROOT/mode/name)
            assert z["model"]==report["policy_sha"] and z["seed"]==base["seed"] and z["bank"]==base["bank"]
            parts.append(z["outcomes"])
            if mode.endswith("_gate"):
                assert z["step_model"]==report["step_sha"]
                calls.extend(z["calls"])
        out=np.concatenate(parts)
        report[mode]=compare(ref,out)
        report[mode+"_tasks"]={k:compare(ref[tasks==j],out[tasks==j]) for j,k in enumerate(TASKS)}
        if calls:
            c=np.asarray(calls)
            assert (c<=out[:,3]).all()
            report["never_routed_different_outcome_or_length"]=int(np.any(ref[c==0]!=out[c==0],axis=1).sum())
            report["routing"]=dict(actions=int(c.sum()),total=int(out[:,3].sum()),episodes=int((c>0).sum()))
        print(mode,report[mode],flush=True)
    Path(arm+"_results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
