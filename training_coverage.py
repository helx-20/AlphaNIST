"""Compare reset coverage and completed episode counts at a fixed transition budget."""
import json
from pathlib import Path
import numpy as np
import torch


def summarize(arm):
    run=Path("runs")/("warm-"+arm)
    log=list(map(json.loads,(run/"log.jsonl").read_text().splitlines()))
    assert len(log)==40 and log[-1]["transitions"]==327680
    saved=torch.load(run/"sampler.pt",weights_only=False,map_location="cpu")
    n=saved["cnt"]-1  # one initial observation per reset, excluded
    assert len(n)==6400 and n.min()>=0 and n.sum()==sum(r["episodes"] for r in log)
    fail=sum(round(r["episodes"]*(1-r["success"])) for r in log)
    return dict(transitions=log[-1]["transitions"],completed=int(n.sum()),failures=fail,
                failure_fraction=float(fail/n.sum()),distinct_resets=int((n>0).sum()),
                max_visits=int(n.max()),mean_completed_length=float(
                    sum(r["ep_len"]*r["episodes"] for r in log)/n.sum()))


if __name__=="__main__":
    report={k:summarize(k) for k in ("uniform","beta","risk_iw","state")}
    print(report)
    Path("training_coverage.json").write_text(json.dumps(report,indent=2)+"\n")
