"""Reconcile both the 16 mm exception and all task deltas against an existing interim run."""
import json
from pathlib import Path
from catalog_progress import task_gains,validate,ORDER


def test():
    d=json.loads((Path(__file__).parent/'catalog57.json').read_bytes())
    validate(d,57)
    base,delta=task_gains(d)
    assert sum(base)==100851 and len(base)==5
    assert [delta[k][1] for k in ORDER]==[-50,-39,-44,-43,-8,-25,-50]
    for key in ('clean','safety','timeout'):
        v=d['pairs']['flowplain_minus_flatplain']['outcomes'][key]['by_task']
        ref=v[:]
        v[0]-=1
        v[1]+=1
        try:
            task_gains(d)
        except AssertionError:
            v[:]=ref
        else:
            raise AssertionError('accepted a wrong task with a correct sum')


if __name__=='__main__':
    test()
    print('CATALOG_PROGRESS_OK')
