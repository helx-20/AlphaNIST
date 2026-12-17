"""Count actual completed training failures by reset row using intact outcome buffers."""
import json
from pathlib import Path
import numpy as np
import torch
from frozen_fit import dataset


def audit(arm,original):
    run=Path("runs")/("warm-"+arm)
    saved=torch.load(run/"sampler.pt",weights_only=False,map_location="cpu")
    count=saved["cnt"]
    history=saved["buf"]
    assert count.max()<=history.shape[1] and count.min()>=1
    assert np.array_equal(history[:,0],original)
    n=count-1
    fails=n-(saved["sum"]-original)
    assert (fails>=0).all() and (fails<=n).all()
    log=list(map(json.loads,(run/"log.jsonl").read_text().splitlines()))
    assert len(log)==40 and sum(r["episodes"] for r in log)==n.sum()
    assert sum(round(r["episodes"]*(1-r["success"])) for r in log)==fails.sum()
    return dict(episodes=int(n.sum()),failures=int(fails.sum()),distinct_resets=int((n>0).sum()),
                distinct_failed_resets=int((fails>0).sum()),failures_after_first=int(np.maximum(fails-1,0).sum()),
                original_failure_visits=int(n[original==0].sum()),original_failure_new_failures=int(fails[original==0].sum()))


if __name__=="__main__":
    y=dataset("train")[3][:,0]
    report={arm:audit(arm,y) for arm in ("risk_iw","state")}
    print(report)
    Path("failure_sources.json").write_text(json.dumps(report,indent=2)+"\n")
