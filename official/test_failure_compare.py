"""Check the four-way contrast, deadline, simultaneous labels and training windows."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from failure_compare import change_of_gap,cutoff_changes,durations,windows


def test():
    # The first column improves from a gap of -1 to +1. Do not collapse this to +1.
    x=np.array([[1,1,0,0]]*5)
    y=np.array([[0,1,0,0]]*5)
    keys=dict(old_control=x,old_loss=y,control=y,tree=x)
    z=np.zeros_like(x)
    result=change_of_gap(keys,z)
    for row in result.values():
        assert set(row)=={'pp','interval'} and row['pp']==50. and row['interval']==[50.,50.]
    a=np.array([[375,350,25,375]]*5)
    b=np.array([[200,351,100,375]]*5)
    r=durations(a,x)
    assert r['all']['clean_through']==dict(zip(('100','200','350','375'),[0,0,5,10]))
    assert r['all']['mean_actions']==362.5
    assert durations(b,z)['all']['mean_actions'] is None
    change=cutoff_changes(a,b,x,y,z)
    assert change['all']==dict(both=5,mean_change=1.) and change['rj45']==dict(both=1,mean_change=1.)
    assert change['through_350']['macro']['pp']==-25.
    with TemporaryDirectory() as tmp:
        p=Path(tmp)/'training.log'
        def write(safety):
            row=[[5242880,150,146,safety,147]]*5
            p.write_text(''.join(f'FIVE_WINDOW {i*3200} {row}\n' for i in range(1,12)))
        write(3)
        counts=windows(p)
        assert counts['all']['steps']==262144000 and counts['all']['done']==7500
        assert counts['all']['safety']==150 and counts['all']['timeout']==50
        assert counts['all']['simultaneous']==50
        assert counts['tasks']['rj45']['clean']==1460
        assert len(counts['task_windows']['rj45'])==10
        write(5)
        try:
            windows(p)
        except AssertionError:
            pass
        else:
            raise AssertionError('safety count exceeded unresolved terminations')


if __name__=='__main__':
    test()
    print('PASS')
