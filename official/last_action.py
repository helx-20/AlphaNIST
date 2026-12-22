"""How often do new stochastic continuations still succeed at a one-action lead?"""
from pathlib import Path
import json
import sys

import numpy as np
import torch

from drift_plan import CLOCK, COPIES, LANES, WARM
from drift_report import check_replay, check_stream
from drift_source import bindings
from five import TASKS
from state_risk import digest, load


def reduce(keys, slot, task, length, unsafe, timeout):
    assert keys.ndim==1 and slot.shape==task.shape==keys.shape
    assert length.shape==unsafe.shape==timeout.shape==(len(keys),COPIES)
    assert not (unsafe & timeout).any() and (length>0).all()
    assert unsafe.dtype==timeout.dtype==bool
    unique,first,index,n=np.unique(keys,return_index=True,return_inverse=True,return_counts=True)
    index=index.ravel()
    for v in (task,slot):
        assert np.array_equal(v,v[first][index])
    assert np.all(np.isin(task,np.arange(len(TASKS))))
    def count(mask):
        return np.bincount(index,weights=mask.sum(1),minlength=len(n)).astype(np.int64)
    first_bad=count(unsafe & (length==1))
    later_bad=count(unsafe & (length>1))
    success=count(~(unsafe|timeout))
    timed=count(timeout)
    runs=n*COPIES
    assert np.array_equal(first_bad+later_bad+success+timed,runs)

    def report(mask):
        size=int(mask.sum())
        return dict(frames=size,slots=len(np.unique(slot[first][mask])),runs=int(runs[mask].sum()),
                    immediate_safety=int(first_bad[mask].sum()),later_safety=int(later_bad[mask].sum()),
                    timeout=int(timed[mask].sum()),clean=int(success[mask].sum()),
                    any_clean=int((success[mask]>0).sum()),
                    all_clean=int((runs[mask]==success[mask]).sum()),
                    frame_mean_clean=float((success[mask]/runs[mask]).mean()) if size else None)
    return dict(all=report(np.ones(len(unique),bool)),
                by_task={label:report(task[first]==i) for i,label in enumerate(TASKS)})


def run(root,it):
    cfg,model,panel,_,_=bindings(root,it)
    path=Path(__file__).with_name(f'drift{it}.json')
    report=json.loads(path.read_bytes())
    assert cfg==report['config'] and digest(model)==cfg['sha']
    folder=root/'balanced20'/f'drift{it}'
    a,b=folder/'sources.pt',folder/'gate.pt'
    assert digest(a)==report['sources'] and digest(b)==report['replay']
    d,z=load(a),load(b)
    assert z['cfg']==d['cfg']==cfg and z['source']==report['sources']
    assert d['signature']==z['signature']==report['original_signature']
    root_id,slot,age,_=check_stream(d,load(panel)['bank']['cells'].long())
    length,safety,timeout=check_replay(z,age)
    rows=d['tickets'].long()
    t,l=WARM+rows[:,1]*CLOCK,rows[:,3]
    selected=d['tape'][t,l,5].bool()
    key=(t*LANES+l)[selected]
    assert selected.any() and key.unique().numel()==root_id[selected].unique().numel()
    result=reduce(key.numpy(),slot[selected].numpy(),rows[selected,2].numpy(),
                  length[selected].numpy(),safety[selected].numpy(),timeout[selected].numpy())
    return dict(iteration=it,policy=cfg['sha'],source_report=digest(path),
                original_safety=report['original']['safety'],
                source_frames=int((t*LANES+l).unique().numel()),**result)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps([run(Path(sys.argv[1]),i) for i in (53000,54000,59000)],indent=2,allow_nan=False))
