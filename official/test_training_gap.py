"""Regression tests for the train/evaluation denominator and the historical time course."""
import json
import numpy as np

from training_law import counts
from training_gap import ROOT,rate,recount,match


def reject(fn):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError('inconsistent totals')


def test():
    # One success and one safety failure with a simultaneous assembly flag per task.
    rows=np.tile(np.array([100,3,1,1,2]),(5,1))
    expected=np.ones((5,3),dtype=int)
    assert np.array_equal(recount(rows),expected)
    assert rate(expected)['macro']==1./3.
    y=expected.copy()
    y[0,0]=6
    assert rate(y)['macro']<rate(y)['pooled']
    bad=rows.copy()
    bad[0,4]=3
    reject(lambda:recount(bad))
    t=np.repeat(np.arange(5),4)
    result=np.tile([1,2,3,0],5)
    w=np.tile([1.5,1.,.5,1.],5)
    reject(lambda:counts(t,result,w,np.ones_like(t,dtype=bool)))
    z={k:counts(t,result,v,result>0) for k,v in [('raw',np.ones_like(w)),('target',w),('squares',w*w)]}
    assert np.array_equal(z['raw'],expected)
    assert rate(z['target'])['macro']==.5
    assert rate(z['target'])['safety']==1./6.
    law={k:z for k in ('all_closed','last100_closed','last100_complete_starts')}
    good=match(rows[None],np.full((1,5),1.5),law)
    assert good['last100_closed']['ess']<15
    reject(lambda:match(rows[None],np.full((1,5),2.),law))


def evidence():
    v=json.loads((ROOT/'trainingGap60.json').read_bytes())
    t=v['gap']['results']
    for q in t.values():
        assert abs(sum(q['test'][k] for k in ('macro','timeout','safety'))-1)<1e-10
    assert t['eight_weaklong54']['test']['mass']==[101448,698,254]
    assert t['original_plain59']['test']['mass']==[100511,988,901]
    a=t['eight_weaklong54']['train']
    assert round(a['last100_closed']['raw']['macro']*100,3)==97.919
    assert round(a['last100_closed']['target']['macro']*100,3)==99.212
    assert round(a['last100_complete_starts']['target']['macro']*100,3)==99.205
    h=v['historical']['arms']
    for k,q in h.items():
        assert [r['at'] for r in q]==list(range(54000,60000,1000))
        assert all(0<=r['by100']<=r['clean'] and r['clean']+r['safety']+r['timeout']==20480 for r in q)
    assert [r['timeout'] for r in h['control_continuous_bonus']]==[46,35,40,57,42,46]


if __name__=='__main__':
    test()
    evidence()
    print('TRAIN_GAP_OK')
