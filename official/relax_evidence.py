"""Authenticate the actual PPO coefficients independently of the unchanged reference accounting."""
from pathlib import Path
import re

import numpy as np

from relax_lock import PILOT,STEPS,SEEDS,TRIALS
from relax_verify import TRAIN
from state_risk import load,digest


def check(d):
    n=d['updates']
    assert d['code']==TRAIN and d['loss_rule']=='sqrt-split' and d['method'] in TRIALS
    assert n in (PILOT,STEPS) and d['entropy']==0 and d['arm']=='tree'
    assert d['seeds']==list(SEEDS) and len(d['ranks'])==len(SEEDS)
    assert d['total']['steps']==n*32*8192
    for s,r in zip(SEEDS,d['ranks'],strict=True):
        out=r['optimizer']
        assert r['seed']==s and re.fullmatch(r'[a-f0-9]{64}',out['source'])
        assert r['steps']==out['rows']==n*32*4096
        assert r['raw_failures']==out['failed'] and r['branches']['copies']>0
        assert 'normalized_failure_weight' not in r
        a=np.asarray(out['stats'])
        assert a.shape==(4,3,5,4) and np.isfinite(a).all() and (a>=0).all()
        np.testing.assert_allclose(a[0].sum((1,2)),out['rows'],rtol=1.e-7)
        assert np.array_equal(a[1,0].sum(1),np.asarray(r['by_task'])[:,2])
        assert out['loss_on_failures']==a[1,2].sum()
        assert a[0,2,:,:2].sum()>a[0,1,:,:2].sum()
        np.testing.assert_allclose(r['reference_terminal_weight'],a[1,1].sum(),rtol=2.e-7)


def audit(root,d,tasks,p):
    from grow_novel import rows_for
    from relaxed_replay import worker
    import torch
    rows=rows_for(root,d,p,SEEDS)
    n=d['updates']
    meta=dict(d,ticks=n*32,entropy_on=0,entropy_off=n)
    for row,r in zip(rows,d['ranks'],strict=True):
        s=r['seed']
        path=root/'target20'/'search'/d['stem']/f'relaxed-{s}.pt'
        record=load(path)
        assert (record['seed'],record['ticks'],record['policy'])==(s,n*32,'sqrt-split')
        actual=record['values']
        assert actual.shape==(n,32,4096) and actual.dtype==torch.float32
        z,squares=worker(root,meta,r,row,tasks,p,actual.numpy())
        assert not z[0].any() and not squares[0].any()
        r['reference_terminal_weight']=r.pop('normalized_failure_weight')
        r['optimizer']=dict(source=digest(path),rows=actual.numel(),failed=len(row['where']),
                            stats=z[1].tolist(),squares=squares[1].tolist(),
                            loss_on_failures=float(z[1,1,2].sum()))
        del record,actual
    d['stats_axes']=[['all','failed_terminal','failure_reach','any_failed_descendant'],
                     ['count','reference','optimizer'],['gear','peg16','peg12','rod8','rj45'],[3,6,12,16]]
    check(d)
    return d
