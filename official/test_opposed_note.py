"""Layout and axis checks only, never a substitute for a matched evaluation."""
from pathlib import Path
from copy import deepcopy
import json
import numpy as np
from opposed_note import check,render,conclusion
from opposed_stats import contrast,ORDER,RESULTS,decisions,REF
from probe_stats import intervals,ORDER as PRIOR


def fixture():
    # Keep layout tests anchored to an unrelated former trajectory.
    d=json.loads(Path(__file__).with_name('probeScale76.json').read_bytes())
    cols=[PRIOR.index((l,m if m in REF else 'price',a)) for l,m,a in ORDER]
    c=np.array(d['stats']['counts'])[:,:,cols]
    y=c[0].sum(0)/1024
    p,_=contrast(y)
    q,_=contrast(y+np.random.default_rng(20261226).normal(0,.025,(1000,48)))
    a=intervals(p,q,list(p))
    return dict(**a,decisions=decisions(a['items']),seed=7341,strata=25,draws=5000,checked=22,
                order=ORDER,outcomes=RESULTS,counts=c.tolist())


def test():
    d=fixture()
    check(d)
    s=render(d)
    assert '反向配对' in s and '区间' in s and s.count('| 80 |')==2
    assert '配对' in s and 'RJ45' in s
    for k in ('seed','draws','strata','family','critical','checked','data','direction','width','slope','end','decision'):
        x=deepcopy(d)
        rows=x['items']
        if k=='data':
            x['counts'][1][2][0]+=1
        elif k=='direction':
            rows['scaled_plain_mean']['direction']='invalid'
        elif k=='width':
            rows['native_plain_mean']['se']+=1.e-3
        elif k=='slope':
            rows['native_sprint_slope']['pp']+=1.e-3
        elif k=='end':
            rows['native_sprint_80']['joint'][1]-=1.e-3
        elif k=='decision':
            x['decisions']['sprint']['average']=None
        else:
            x[k]+=1
        try:
            check(x)
        except AssertionError:
            continue
        raise AssertionError(k)
    v=d['decisions']['sprint']
    v.update(average=True,accelerating=False)
    assert '尚未检出加速' in conclusion(d,'sprint')
    v.update(accelerating=True)
    assert '达到预先' in conclusion(d,'sprint')
    print('OPPOSED_NOTE counts, 12 counterexamples, independent speed and level decisions')


if __name__=='__main__':
    test()
