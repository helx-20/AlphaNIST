import numpy as np

from last_action import reduce, TASKS


def run():
    keys=np.array([10,12,10])
    slot=np.array([7,9,7])
    task=np.array([2,3,2])
    length=np.array([[1,2],[8,1],[3,4]])
    safety=np.array([[1,0],[0,0],[1,0]],bool)
    timeout=np.array([[0,1],[0,0],[0,0]],bool)
    data=reduce(keys,slot,task,length,safety,timeout)
    x=data['all']
    assert x['frames']==2 and x['runs']==6 and x['clean']==3
    assert x['any_clean']==2 and x['all_clean']==1
    assert x['later_safety']==x['immediate_safety']==x['timeout']==1
    assert x['frame_mean_clean']==.625
    assert data['by_task'][TASKS[0]]['frame_mean_clean'] is None
    assert data['by_task'][TASKS[2]]['frame_mean_clean']==.25
    for changed in ((keys,slot+np.arange(3),task),(keys,slot,task+np.array([0,0,1]))):
        try:
            reduce(*changed,length,safety,timeout)
        except AssertionError:
            continue
        raise AssertionError('conflicting source metadata')
    print('LAST_ACTION_OK')


if __name__=='__main__':
    run()
