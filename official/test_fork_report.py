"""Check clustered intervals for both record- and slot-weighted quantities."""
import numpy as np
from fork_report import cluster_stats, quality


def test():
    slots=np.array([2,2,2,2,7,9])
    p=np.array([0.,0.,0.,1.,.5,.75])
    stats=cluster_stats(slots,p)
    assert stats['distinct_slots']==3 and stats['largest_slot_records']==4 and stats['single_record_slots']==2
    assert stats['equal_slot_mean']==.5 and p.mean()==.375
    rng=np.random.default_rng(53000)
    draws=rng.choice([2,7,9],size=(5000,3))
    values={u:p[slots==u] for u in np.unique(slots)}
    record=[np.concatenate([values[u] for u in row]).mean() for row in draws]
    equal=[np.mean([values[u].mean() for u in row]) for row in draws]
    for a,name in [(record,'record_interval'),(equal,'equal_slot_interval')]:
        assert np.allclose(stats[name],np.percentile(a,[2.5,97.5]))
    paired=cluster_stats(slots,p-1,paired=True)
    assert paired['equal_slot_difference']==-.5
    assert np.allclose(np.subtract(stats['equal_slot_interval'],1),paired['equal_slot_interval'])
    assert cluster_stats(slots[:1],p[:1])['equal_slot_interval']==[0.,0.]


def test_recurrence():
    # One source (index zero) has a matched control in each window.
    rows=dict(slot=np.array([42]),length=np.array([30]),tick=np.array([90]),
              cell=np.array([0]),flags=np.array([[0,0,1,0,0,0]],dtype=bool))
    for k in (5,10,20):
        for p in (32,8,1):
            rows[f'eligible_{p}_{k}']=np.array([True])
            rows[f'hit_{p}_{k}']=np.array([True])
    leads=np.repeat([5,10,20],2)
    control=np.tile([False,True],3)
    meta=dict(id=np.zeros(6,dtype=int),slot=np.where(control,45,42),lead=leads,age=30-leads,
              control=control,cell=np.zeros(6,dtype=int),top=~control,
              score=np.where(control,.1,.7),lane=np.where(control,1,0))
    length=np.full((6,32),12)
    length[:,30:]=leads[:,None]
    fail=np.tile(~control[:,None],(1,32))
    fault=np.zeros_like(fail)
    flags=np.zeros((6,32,6),dtype=bool)
    flags[:,:,2]=fail
    flags[:,:,4]=~fail
    out=quality(({'config':{'tasks':list('abcde')}},rows,meta,
                 dict(length=length,fail=fail,fault=fault,flags=flags,error=np.zeros((6,2,20)))))
    for k,z in out['leads'].items():
        expected=int(k>=12)
        assert z['all']['mean']==1 and z['all']['all_30']==1
        assert z['all']['by_lead']['all_30']==expected
        assert z['matched']['source']['states']==1 and z['matched']['difference']==1
        assert z['matched']['by_lead']['difference']==expected
        assert z['repeatable_active']['high_risk_safety_at_least_90pct_by_lead']==expected
        assert z['excluding']['42']['all'] is None


if __name__=='__main__':
    test()
    test_recurrence()
    print('PASS')
