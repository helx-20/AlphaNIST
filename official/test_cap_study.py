"""Reject false claims of spared task capacity and mismatched controls."""
from copy import deepcopy
import json
from pathlib import Path

import cap_study as s
from test_prior_study import rejected
from search_trial import Trial
from state_risk import digest


def test():
    path=Path(__file__).with_name('historyScreen.json')
    assert digest(path)==s.BASELINE
    data=s.baseline(json.loads(path.read_text()))
    assert data['evaluation']['models']['ordinary']['success']==20240
    assert list(s.CONFIG)==['exceptplug','lowplug','onlyplug','eighth']
    assert s.SEEDS==[110,112] and s.BANKS==[2461000+100*i for i in range(4)]
    counts=dict(ordinary=20240,**{m:20240 for m in s.SLATE})
    assert s.nominate(counts)[1] is None
    for m in reversed(s.SLATE):
        counts[m]+=1
        assert s.nominate(counts)[1]==m
        t=Trial(m,110,1000)
        assert t.control==Trial('ordinary',110,1000)
        assert t.seeds==(110,111)
        assert Trial(m,112,1000).seeds==(112,113)
        ds=s.CONFIG[m]
        by=[[128,100,128//d if d else 0] for d in ds]
        f=dict(copies=sum(v[2] for v in by),by_task=by)
        r=dict(reset_divisor=ds,period=1,path_limit=32,scale_sha=s.SWEEP,
               divide_by_path=True,score_scales=s.scales(),updates=1000,
               ranks=[dict(forks=f),dict(forks=deepcopy(f))])
        s.budget(r,m)
        rejected(lambda:s.budget(dict(r,divide_by_path=False),m))
        rejected(lambda:s.budget(dict(r,reset_divisor=4),m))
        rejected(lambda:s.budget(dict(r,scale_sha='0'*64),m))
        for j in range(5):
            v=deepcopy(r)
            violated=v['ranks'][1]['forks']
            violated['copies']+=1
            violated['by_task'][j][2]+=1
            rejected(lambda:s.budget(v,m))
    rejected(lambda:s.nominate(dict(counts,extra=20241)))
    print('CAP_STUDY_OK')


if __name__=='__main__':
    test()
