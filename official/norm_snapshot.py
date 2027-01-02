"""Verify a released checkpoint without waiting for the entire training leg.

Snapshot checks do not replace the end-of-run reset and draw ledger review.
"""
import argparse
import json
from pathlib import Path
import re

import torch

from norm_review import (DEVICES,RISK,BANK, BASE, CERT, METHODS, N, check_version,
                          checkpoint, events, full_catalog, sha, load)


def prefix(log, tag, method, n, version, risk, cut):
    data=events(log,tag,method,n,version,risk,cut=cut)
    return data


def snapshot(home, shared, tag, version, cut, score=None, risk='-'):
    parts=re.fullmatch(r'Clean('+'|'.join(m.capitalize() for m in METHODS)
                       +r')([a-z]+)GrowplainS96U([0-9]+)', tag)
    assert parts
    method,v,n=parts.groups()
    n=int(n)
    method=method.lower()
    assert 0<cut<=n and n in (8,7000) and method=='rows' and v in DEVICES
    stage=shared/'work/NIST-official'/('clean130'+v)
    check_version(stage,version)
    mask=full_catalog()
    assert not mask.any() and CERT=='8a39d2abd3999ab73c34db2476849cddf303ce389b35826850f9a700589b4a90'
    if v=='fnhb':
        assert score is None and risk=='-'
    else:
        assert score and sha(score)==risk
        d=load(score)
        assert d['summary']['at']==128000 and risk==RISK
    job=home/'work/jobs'/tag
    assert (job/'code.commit').read_text().strip()==version
    work=home/'work/NIST-official'
    # Use only complete log lines. Verification requires the simulator watermark.
    raw=(work/(tag+'.log')).read_bytes()
    log=raw[:raw.rfind(b'\n')+1].decode('utf-8')
    data=prefix(log,tag,method,n,version,risk,cut)
    ck=checkpoint(job,log,cut,data['96']['last_lr'],leg=n)
    model,=job.glob("logs/rsl_rl/nist/*/model_"+str(113000+cut)+".pt")
    assert model.is_file() and not model.with_suffix('.unverified').exists()
    return dict(run=tag, code=version, method=method, leg=n, updates=cut,
                steps=2*N*cut, score=risk, bank=BANK, screen=CERT, parent=BASE,
                checkpoint=ck, streams=data, file=str(model.relative_to(home)),
                sha_launch=sha(work/f'{tag}.sh'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('home',type=Path)
    p.add_argument('shared',type=Path)
    p.add_argument('tag')
    p.add_argument('version')
    p.add_argument('cut',type=int)
    p.add_argument('--score',type=Path)
    p.add_argument('--risk',default='-')
    torch.set_num_threads(2)
    print(json.dumps(snapshot(**vars(p.parse_args())),allow_nan=False,sort_keys=True))
