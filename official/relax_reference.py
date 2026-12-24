"""Recover original C coefficients and the counterfactual D weights on its unchanged training rows."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from finish_lock import SEEDS,STEPS,spec
from finish_state import TRAIN,doc
from grow_loss_replay import worker
from grow_novel import rows_for
from pool_evidence import inputs
from relax_lock import TRIALS,reference
from state_risk import digest


def replay(root,d,tasks,p,seeds):
    n=d['updates']
    assert d['arm']=='tree'
    rows=rows_for(root,d,p,seeds)
    # Both C arms have a single window. For a smoke test, the complete record also forms one window.
    meta=dict(d,ticks=n*32,entropy_on=0,entropy_off=n)
    results=[]
    for row,r in zip(rows,d['ranks'],strict=True):
        z,squares=worker(root,meta,r,row,tasks,p)
        assert not z[0].any() and not squares[0].any()
        a=z[1]
        assert a.shape==(4,3,5,4) and np.isfinite(a).all() and (a>=0).all()
        np.testing.assert_allclose(a[0].sum((1,2)),r['steps'],rtol=1.e-7)
        assert np.array_equal(a[1,0].sum(1),np.asarray(r['by_task'])[:,2])
        np.testing.assert_allclose(r['normalized_failure_weight'],a[1,1].sum(),rtol=2.e-7)
        assert a[0,2,:,:2].sum()>a[0,1,:,:2].sum()
        results.append(dict(seed=r['seed'],stats=a.tolist(),squares=squares[1].tolist()))
    return results


def run(root):
    entries,stamp=doc()
    tasks,_,p,_=inputs(root)
    results={}
    for key in TRIALS:
        name=reference(key)
        stem,arm=spec(name,STEPS)
        path=Path(stem+'.json')
        d=json.loads(path.read_bytes())
        assert (d['stem'],d['method'],d['code'],d['updates'])==(stem,name,TRAIN,STEPS)
        assert d['arm']==arm=='tree' and d['anchors']==stamp and d['seeds']==list(SEEDS)
        assert d['initial_lr']==entries[name]['lr'] and d['table']==entries[name]['table']
        assert d['log']==digest(path.with_suffix('.log')) and not d['solver_faults']
        assert d['entropy']==0.
        assert 'loss_rule' not in d and d['total']['steps']==STEPS*32*8192
        results[name]=dict(audit=digest(path),ranks=replay(root,d,tasks,p,SEEDS))
    return dict(anchors=stamp,results=results)


if __name__=='__main__':
    torch.set_num_threads(4)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
