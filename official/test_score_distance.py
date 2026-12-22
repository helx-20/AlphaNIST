"""One failed source and multiple descendants, including a fork on a rollout boundary."""
import numpy as np
from score_distance import timing


def run():
    # Each lane is a series of segments with (first tick, root, path).
    paths=[[(0,0,1),(1,0,2),(5,0,4),(6,24,1)],
           [(0,1,1),(1,0,2),(32,0,4),(33,0,32)],
           [(0,2,1),(5,0,4),(10,42,1),(12,42,3),(31,42,18)],
           [(0,3,1),(2,11,1),(3,11,2),(32,0,4),(35,143,1)]]
    parts=[]
    for a in paths:
        for i,(t,r,d) in enumerate(a):
            parts.append((t,a[i+1][0] if i+1<len(a) else 64,r,r%5,d))
    times=np.array(parts).T
    def load(t,l,r,weight):
        return [4*t+l,r,r%5,1,weight,weight,0]
    rows=np.array([load(1,3,3,1),load(5,0,0,.25),load(9,2,0,.25),
                   load(31,3,11,.5),load(34,3,0,.25),load(63,2,42,1/18),
                   load(63,1,0,1/32)],float)
    z=timing(times,rows,4,64)
    a=z['safety']
    assert [r['count'] for r in a['by_lead'].values()]==[1,1,2,2,1]
    assert a['within5']['count']==3 and a['within5']['roots']==1
    assert a['within5']['same_rollout']==2 and a['within5']['mass']==.75
    assert a['total']['count']==7 and a['total']['roots']==4
    assert a['total']['same_rollout']==4 and a['total']['cannot_double']==2
    assert a['total']['at_limit']==1 and z['timeout']['total']['count']==0
    for col in [0,1,2]:
        broken=rows.copy()
        broken[1,col]+=1
        try:
            timing(times,broken,4,64)
        except AssertionError:
            pass
        else:
            raise AssertionError('wrong segment')
    print('SCORE_DISTANCE_OK')


if __name__=='__main__':
    run()
