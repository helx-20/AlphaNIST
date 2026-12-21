"""Check clustered intervals for both record- and slot-weighted quantities."""
import numpy as np
from fork_report import cluster_stats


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


if __name__=='__main__':
    test()
    print('PASS')
