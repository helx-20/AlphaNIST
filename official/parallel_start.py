"""Stage reset catalogs from a running paired control. Final audits remain mandatory."""
import json
from pathlib import Path
import re
import shutil
import sys

import torch

from capture import check_disjoint
from search_trial import Trial,SCORED,ONLINE,TUNED
from state_risk import digest, load
from target_training import fingerprint


def records(trial, log):
    """Require the exact two workers, completed writes and first observation digests."""
    lines=log.read_text().splitlines()
    if any(any(s in line for s in ('SOLVER_FAULT','Traceback','Error:','Exception:')) for line in lines):
        raise ValueError('control log reports a failure')
    assert sorted(s for s in lines if s.startswith('SEARCH_START '))==[
        f'SEARCH_START {trial.stem} {k} 0.0 {trial.updates}' for k in trial.seeds]
    data={}
    for line in lines:
        if not line.startswith('TARGET_START '):
            continue
        _,arm,worker,sha,initial,change,diff,origin=line.split()
        seed=int(worker)
        assert arm=='control' and seed in trial.seeds and seed not in data
        assert all(re.fullmatch('[0-9a-f]{64}',v) for v in (sha,initial))
        assert float(change)==0 and int(diff)==0 and origin=='age_zero'
        data[seed]=dict(seed=seed,bank=sha,initial=initial)
    assert set(data)==set(trial.seeds)
    return data


def stage(root,t,logs=Path('.')):
    """Use check mode to launch the method after this operation."""
    if (t.name not in (*SCORED,*ONLINE,*TUNED,'mean','split') or t.offset or t.first==66
            or t.reference(root)!=t.control.folder(root) or t.entropy!=0):
        raise ValueError('expected a new pair of workers with its own ordinary catalogs')
    src=t.reference(root)
    dest=t.folder(root)
    if dest.exists() or (logs/(t.stem+'.log')).exists():
        raise FileExistsError(t.stem)
    records_by_seed=records(t.control,logs/(t.control.stem+'.log'))
    peers=[]
    inputs=[]
    for seed in t.seeds:
        r=records_by_seed[seed]
        f=src/f'catalog-{seed}.pt'
        assert digest(f)==r['bank']
        catalog=load(f)
        assert catalog['seed']==seed
        assert catalog['state'].shape==(8192,72) and catalog['cells'].shape==(8192,)
        assert catalog['mu'].shape==(4096,13) and catalog['friction'].shape==(4096,14,3)
        assert all(torch.isfinite(catalog[k]).all() for k in ('state','mu','friction','scores','high'))
        r['material']=fingerprint([catalog['mu'],catalog['friction']])
        assert r['material']==catalog['material']
        for other in peers:
            check_disjoint(catalog,other)
        peers.append(catalog)
        inputs.append((f,r['bank']))
    dest.mkdir(parents=True,exist_ok=False)
    for f,sha in inputs:
        with f.open('rb') as source, (dest/f.name).open('xb') as output:
            shutil.copyfileobj(source,output)
        assert digest(dest/f.name)==digest(f)==sha
    t.check(root)
    return dict(control=t.control.stem,method=t.stem,
                ranks=[records_by_seed[k] for k in t.seeds],final_audit_required=True)


if __name__=='__main__':
    t=Trial(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
    print(json.dumps(stage(Path(sys.argv[1]),t),indent=2,allow_nan=False))
