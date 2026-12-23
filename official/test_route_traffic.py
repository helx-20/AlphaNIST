"""Checks on real traces from the two routing modes of the validation pilot."""
from copy import deepcopy
from pathlib import Path
import sys
import numpy as np

from route_evidence import read,totals
from route_report import traffic
from route_tables import DEV


def run(root):
    data={}
    for mode in ('step','start'):
        record,x=read(root,'poolplain55',mode,.05,DEV[0])
        by_task=[totals({k:v[x['task']==i] for k,v in x['trace'].items()}) for i in range(5)]
        data[mode]=dict(pooled=record['routing'],by_task=by_task)
    rows=traffic(data)
    assert sum(v[1] for v in rows)==20480
    assert sum(v[2] for v in rows)==sum(v[-1] for v in rows)==3407
    assert all(v[2]==v[-1] for v in rows)
    assert sum(v[3] for v in rows)>3407
    for field in ('first_return','first_new'):
        bad=deepcopy(data)
        bad['step']['by_task'][0][field]['episodes']+=1
        try:
            traffic(bad)
        except AssertionError:
            continue
        raise AssertionError('corrupt task aggregation was accepted')


if __name__=='__main__':
    run(Path(sys.argv[1]))
    print('routing traffic checks passed')
