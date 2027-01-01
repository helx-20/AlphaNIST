"""Verify a released checkpoint without waiting for the entire training leg.

Snapshot checks do not replace the end-of-run reset and draw ledger review.
"""
import argparse
import json
from pathlib import Path
import re

import torch

from clean_review import (BANK, BASE, CERT, METHODS, N, check_version,
                          checkpoint, events, fields, read, sha, load)


def prefix(log, tag, method, n, version, risk, cut):
    data=events(log,tag,method,n,version,risk,cut=cut)
    if cut==n:
        assert fields(log,'TARGET_END') and len(fields(log,'TARGET_END'))==2
    return data


def snapshot(home, shared, tag, version, cut, score=None, risk='-'):
    parts=re.fullmatch(r'Clean('+'|'.join(m.capitalize() for m in METHODS)
                       +r')([a-z]+)GrowplainS80U([0-9]+)', tag)
    assert parts
    method,v,n=parts.groups()
    n=int(n)
    method=method.lower()
    assert 0<cut<=n<=4000
    stage=shared/'work/NIST-official'/('clean130'+v)
    check_version(stage,version)
    mask,row=read(shared/'training/screen130/v1',0,CERT)
    assert row['drop']==mask.sum()==17
    if method in ('base','rows'):
        assert score is None and risk=='-'
    else:
        assert score and sha(score)==risk
        d=load(score)
        assert d['bank']==BANK and d['screen']==CERT
    job=home/'work/jobs'/tag
    assert (job/'code.commit').read_text().strip()==version
    work=home/'work/NIST-official'
    # Use only complete log lines. Verification requires the simulator watermark.
    raw=(work/(tag+'.log')).read_bytes()
    log=raw[:raw.rfind(b'\n')+1].decode('utf-8')
    data=prefix(log,tag,method,n,version,risk,cut)
    ck=checkpoint(job,log,cut,data['80']['last_lr'])
    model,=job.glob("logs/rsl_rl/nist/*/model_"+str(84000+cut)+".pt")
    assert model.is_file() and not model.with_suffix('.unverified').exists()
    return dict(run=tag, code=version, method=method, leg=n, updates=cut,
                steps=2*N*cut, score=risk, bank=BANK, screen=CERT, parent=BASE,
                checkpoint=ck, streams=data, file=str(model.relative_to(home)),
                sha_launch=sha(work/f'run{tag}.sh'))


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
