"""Prequential comparison using exactly the same chronological halves as pool_forecast."""
from pathlib import Path
import sys
import json
import torch
import numpy as np

from global_prior import risk,smooth
from pool_forecast import evaluate,forecast,proposal,split
from state_risk import digest
from fixed_five import TASKS


def measure(history,held,ref):
    tasks,original,p,q=ref
    n,s,t,_=history
    scale=1./(len(q)*q)
    post,stats=risk(original,n,s+t,n*scale,(s+t)*scale)
    # Use the same held cohort for all diagnostics, never the test suite.
    n,s,t,_=held
    y=s+t
    w=p/q
    mean=w@n
    brier=float(w@(post**2*(n-y)+(1.-post)**2*y)/mean)
    cal=dict(brier=brier,predicted=float(w@(post*n)/mean),observed=float(w@y/mean))
    candidates={}
    for k,scores in [('band_history',post),('band_history_root',smooth(post))]:
        r=proposal(scores)
        candidates[k]=forecast(held,scores,p,q,r,tasks)
    assert all(candidates['band_history'][k]==candidates['band_history_root'][k] for k in ('top1','top10'))
    return dict(bands=stats,calibration=cal,candidates=candidates)


def run(root):
    ref,a,b=split(root)
    f=Path('proposalForecast63.json')
    src=json.loads(f.read_bytes())
    assert src['source']==digest(Path('rank63u5000r0.json')) and src['tasks']==list(TASKS)
    repeated=evaluate(a,b,ref)
    assert all(src[k]==v for k,v in repeated.items())
    d=measure(a,b,ref)
    assert abs(d['calibration']['observed']-src['calibration']['history8']['observed'])<1.e-12
    return dict(reference=digest(f),train_births=src['train_births'],test_births=src['test_births'],
                history=src['history'],later=src['later'],projected_only=True,**d)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,indent=2))
