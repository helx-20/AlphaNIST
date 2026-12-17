"""Compare all completed continuations using identical nominal reset/noise keys."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from frozen_fit import dataset
from frozen_rollout import ROOT, TASKS, BASE, verify, digest
from paired import compare


def checked(arm):
    run=Path("runs")/("warm-"+arm)
    original=verify(BASE)["model"]
    start=torch.load(run/"model_000000.pt",map_location="cpu",weights_only=True)["model"]
    assert start.keys()==original.keys() and all(torch.equal(start[k],original[k]) for k in start)
    checkpoint=run/"model_000040.pt"
    state=torch.load(checkpoint,map_location="cpu",weights_only=True)
    assert state["transitions"]==327680 and state["it"]==40
    args=state["args"]
    assert args["initial_sha256"]==digest(BASE) and args["fresh_adam"]
    assert args["sampler"]==(arm if arm in ("uniform","beta") else ("risk_iw" if arm in ("risk_iw","state") else "uniform"))
    rows=list(map(json.loads,(run/"log.jsonl").read_text().splitlines()))
    assert len(rows)==40 and all(np.isfinite(row["kl"]) for row in rows)
    if arm=="state":
        assert args["q_sha"]==digest(ROOT/"state_q.npz")
        assert args["reset_proposal"]=="state_only_oof"
    failed=sum(round(r["episodes"]*(1-r["success"])) for r in rows)
    safety=sum(round(r["episodes"]*r["safety"]) for r in rows)
    assert 0<=safety<=failed
    for task in TASKS:
        name=task+"_eval.npz"
        with np.load(ROOT/arm/name) as cand,np.load(ROOT/"base"/name) as ref:
            assert cand["seed"]==ref["seed"] and ref["model"]==digest(BASE)
    return dataset("eval",arm)[3],dict(sha=digest(checkpoint),train_failures=failed,train_safety=safety,
        completed=sum(r["episodes"] for r in rows),transitions=state["transitions"])


def main():
    ap=argparse.ArgumentParser()
    modes=ap.add_mutually_exclusive_group()
    modes.add_argument("--primary-only",action="store_true")
    modes.add_argument("--state-only",action="store_true")
    args=ap.parse_args()
    primary=args.primary_only
    assert str(ROOT)=="frozen317"
    ref=dataset("eval")[3]
    outcomes={"base":ref}
    runs={}
    arms=["step","sharp"] if primary else ["uniform","beta","risk_iw","state"]
    if args.state_only:
        arms=["risk_iw","state"]
    for arm in arms:
        outcomes[arm],runs[arm]=checked(arm)
    pairs={}
    for i,(a,before) in enumerate(outcomes.items()):
        for b in list(outcomes)[i+1:]:
            pairs[a+"_to_"+b]=compare(before,outcomes[b])
    result=dict(nominal=compare(ref,ref),runs=runs,pairs=pairs)
    print(json.dumps(pairs,indent=2))
    dest="primary_comparison.json" if primary else "continuation_comparison.json"
    if args.state_only:
        dest="environment_results.json"
    Path(dest).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
