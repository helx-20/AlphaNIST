"""Failure critic checks include survivor order, time limits, ties and calibration."""
import json
import numpy as np
from value_check import AGES, TASKS, auc, score, ranked_bins, arrays, check_table


def rejected(fn):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError('accepted an invalid reading')


def run():
    y=np.array([0,0,1,1],bool)
    q=np.array([-.2,.5,.5,1.1])
    s=score(q,y)
    assert auc(y,q)==.875 and auc(y,-q)==.125 and auc(~y,q)==.125
    assert s['brier']==.125 and s['skill']==.5 and s['rmse']**2>s['brier']
    assert s['below']==s['above']==1
    assert score(q,np.ones(4,bool))['auc'] is None
    assert score(q,np.zeros(4,bool))['skill'] is None
    rejected(lambda:score(np.array([1.,2.,3.,np.nan]),y))
    focus=np.repeat([.2,.3,.4],[22,1,17])
    z=ranked_bins(focus,np.full(40,360),np.arange(40)%2==0)
    assert [v['through_350']['n'] for v in z]==[22,18]
    assert [v['late'] for v in z]==[11,9]
    flags=['abnormal','assembly_contact_force','oob','success','time_out']
    # Success at 350, success at 351, simultaneous safety/success,
    # pure timeout, two ordinary early successes, success at 375, early oob.
    lengths=np.tile([350,351,130,375,32,64,375,1],320)
    base=np.array([[0,0,0,1,0],[0,0,0,1,0],[0,1,0,1,0],[0,0,0,0,1],
                   [0,0,0,1,0],[0,0,0,1,0],[0,0,0,1,1],[0,0,1,0,0]])
    end=np.tile(base,(320,1))
    ok=(end[:,3]==1)&~end[:,:3].any(1)
    rows=[]
    for i in range(8):
        value=np.where(ok,0.,-1.)
        readings={str(a):value[lengths>a].tolist() for a in AGES}
        rows.append(dict(length=lengths.tolist(),flags=flags,outcome=end.tolist(),critic_by_age=readings))
    counts=lambda n:dict(clean_through={'350':n*3,'375':n*5})
    ref=dict(all=counts(2560),tasks={k:counts(512) for k in TASKS})
    out=check_table(rows,ref)
    json.dumps(out,allow_nan=False)
    for age in AGES:
        d=out['ages'][str(age)]['all']
        assert d['through_375']['n']==(lengths>age).sum()*8
        assert d['through_375']['brier']==0 and d['through_375']['auc']==1
        assert d['through_350']['brier']==d['late']/d['through_350']['n']
        assert d['late']==5120
    assert len(out['start_bins'])==2
    rows[-1]['critic_by_age']['320'].pop()
    rejected(lambda:arrays(rows,320))
    print('VALUE_CHECK_OK')


if __name__=='__main__':
    run()
