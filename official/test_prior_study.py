"""Freeze one proposal before any independent trial outcomes are inspected."""
import json
from pathlib import Path
from copy import deepcopy

import prior_study as s
from search_trial import Trial
from state_risk import digest
from slot_prior import PRIORS


def rejected(fn):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError("accepted a mismatched reference")


def test():
    path=Path(__file__).with_name('historyScreen.json')
    assert digest(path)==s.BASELINE
    row=json.loads(path.read_text())
    ref=s.baseline(row)
    r=ref['training']['ordinary']
    assert r['stem']==Trial('ordinary',66,1000).stem and r['total']['steps']==262144000
    assert r['solver_faults']==0 and ref['evaluation']['models']['ordinary']['success']==20240
    assert tuple(s.CONFIG)==s.SLATE==tuple(PRIORS)
    assert s.CONFIG==PRIORS
    assert s.SEEDS==[98,100] and s.BANKS==[2458000+100*i for i in range(4)]
    for m in s.SLATE:
        assert Trial(m,98,1000).control==Trial('ordinary',98,1000)
        assert Trial(m,100,1000).seeds==(100,101)
    counts=dict(ordinary=20240,cellvar=20238,cell=20239,variance=20240,softcost=20240)
    assert s.nominate(counts)[1] is None
    for m in s.SLATE[::-1]:
        counts[m]=20241
        net,best=s.nominate(counts)
        assert best==m and net[m]==1
    rejected(lambda:s.nominate(dict(counts,ordinary=20481)))
    rejected(lambda:s.nominate(dict(counts,extra=20480)))
    for field,value in [('success',20241),('sha','0'*64)]:
        other=deepcopy(row)
        other['evaluation']['models']['ordinary'][field]=value
        rejected(lambda:s.baseline(other))
    print('PRIOR_STUDY_OK')


if __name__=='__main__':
    test()
