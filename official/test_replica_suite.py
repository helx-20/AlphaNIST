"""Replay a certificate on a temporary fixture. These are old, same-seed 55k lanes, never new scores."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from global_suite import run
from replica_metric import first_pass, label
from replica_suite import certificate,effect


def reject(fn):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError('bad proof was accepted')


def test(root):
    # Exercise both signs on the old raw outcomes; no trained record or selection lock is written.
    old,panel,slots=run(root,55000)
    methods=('poolplain','pooltree','flowtree','flowplain')
    seeds=(142,144)
    winner='pooltree'
    control='flatplain'
    lock=sha256(b'unit test only').hexdigest()
    names=[label(m,s,59000) for s in seeds for m in (control,winner)]
    rename=dict(zip(names,[m+'55' for m in methods],strict=True))
    clean=np.stack([panel[m] for m in methods]).reshape(2,2,2,*slots.shape)
    info,gains=effect(clean,slots)
    assert [p['net'] for p in info['pairs']]==[171,181] and info['passed']
    d=deepcopy(old)
    for field in ('training','totals'):
        d[field]={k:old[field][v] for k,v in rename.items()}
    for j,k in enumerate(names):
        d['training'][k]=dict(d['training'][k],round=1,choice=lock,method=control if j%2==0 else winner,
                              seed=seeds[j//2],age=59000,entropy_on=4000,entropy_off=1000)
    for row in d['records']:
        for field in ('logs','models'):
            row[field]={k:row[field][v] for k,v in rename.items()}
    d.update(order=names,round=1,at=59000,selected=winner,control=control,choice=lock,
             seeds=list(seeds),passed=True,effect=info)
    with TemporaryDirectory() as tmp:
        report=Path(tmp)/'fixture.json'
        private=report.with_suffix('.npz')
        def emit(record):
            report.write_text(json.dumps(record))
            return sha256(report.read_bytes()).hexdigest()
        d['proof']=certificate(d,clean,slots,private)
        assert certificate(d,clean,slots,private)==d['proof']
        assert first_pass(report,emit(d),lock,winner,seeds)
        reject(lambda:first_pass(report,emit(d),lock,'flowplain',seeds))
        bad=deepcopy(d)
        bad['effect']['pairs'][0]['net']+=1
        reject(lambda:first_pass(report,emit(bad),lock,winner,seeds))
        bad=deepcopy(d)
        bad['training'][names[0]]['method']=winner
        private.unlink()
        bad['proof']=certificate(bad,clean,slots,private)
        reject(lambda:first_pass(report,emit(bad),lock,winner,seeds))
        wrong=slots.copy()
        v=wrong[0,0]
        j=int(np.flatnonzero(v!=v[0])[0])
        v[[0,j]]=v[[j,0]]
        private.unlink()
        d['proof']=certificate(d,clean,wrong,private)
        reject(lambda:first_pass(report,emit(d),lock,winner,seeds))


if __name__=='__main__':
    assert len(sys.argv)==2
    torch.set_num_threads(2)
    test(Path(sys.argv[1]))
    print('historical fixture and evidence rejection tests passed')
