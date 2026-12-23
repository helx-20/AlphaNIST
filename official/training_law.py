"""Recount all terminal outcomes under the recorded training-start probabilities."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from online_report import verify
from search_trial import Trial
from state_risk import digest,load


METHODS=('weaklong','bandlong')


def counts(task,outcome,w,mask):
    assert (w>0).all() and np.isfinite(w).all()
    assert mask.dtype==np.bool_ and np.isin(outcome[mask],[1,2,3]).all()
    return np.stack([np.bincount(task[mask],w[mask]*(outcome[mask]==k),minlength=5)
                     for k in (1,3,2)],1)


def rank_data(root,t,meta,rank):
    seed=t.seeds[rank]
    folder=t.folder(root/'target20')
    path=folder/f'control-{seed}.pt'
    cover=folder/f'coverage-control-{seed}.pt'
    assert digest(path)==meta['record'] and digest(cover)==meta['coverage']
    a=load(path)
    assert a['seed']==seed and a['bank']==meta['bank'] and a['initial']==meta['initial']
    assert a['material']==meta['material'] and a['ticks']==32000
    verify(rank,a,load(cover),4096,method=t.name)
    end,lane,slot,length,result,bits,ticket=a['draw_summary']['rows'].numpy().T
    w=bits.view(np.float32).astype(np.float64)
    task=a['slots']['cells'].long().numpy()[slot]%5
    start=end-length
    tail=(result>0)&(end>28800)
    # Every start in this interval can reach the time limit, even at the right endpoint.
    cohort=(start>=28800)&(start<=32000-350)
    assert tail[cohort].all()
    raw=np.ones_like(w)
    masks=dict(all_closed=result>0,last100_closed=tail,last100_complete_starts=cohort)
    return {k:dict(raw=counts(task,result,raw,m),target=counts(task,result,w,m),
                   squares=counts(task,result,w*w,m)) for k,m in masks.items()}


def run(root):
    reports={}
    for method in METHODS:
        t=Trial(method,66,1000)
        p=Path(t.stem+'.json')
        d=json.loads(p.read_bytes())
        assert d['log']==digest(p.with_suffix('.log')) and d['solver_faults']==0
        assert d['arm']=='control' and d['name']==method and d['entropy']==0.
        parts=[rank_data(root,t,meta,j) for j,meta in enumerate(d['ranks'])]
        assert len(parts)==2
        masks={}
        for k in parts[0]:
            masks[k]={v:(parts[0][k][v]+parts[1][k][v]).tolist() for v in ('raw','target','squares')}
        reports[method]=dict(training=digest(p),model=d['model']['sha'],windows=masks)
    return dict(order=['clean','safety','timeout'],ticks=32000,cohort=[28800,31650],reports=reports)


if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,indent=2))
