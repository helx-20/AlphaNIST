import numpy as np
from path_trajectory import report


def test():
    x=[]
    for t in range(5):
        # successes in the first slot have 1/2 subsequent failures in the other two samples.
        x.extend([[t,t,12,0,1,1,4],[t,t,20,0,2,1,3],[t,t,25,1,4,1,-1],[5+t,t,15,0,0,0,-1]])
    row=report(np.asarray(x))['all']
    assert row['groups']['marked']['other_failed_rate']==.5
    assert row['groups']['marked']['repeats']==10
    assert row['groups']['other']['singles']==5
    assert row['remaining8']==10 and row['alert']==10
    print('PATH_TRAJECTORY same-slot denominator, singletons, outcome split')


if __name__=='__main__':
    test()
