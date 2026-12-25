"""Every status change, including both types of losses and empty conditional subsets."""
import numpy as np
from noise_flip import flow


def test():
    w=np.array([[3,2,5],[7,11,13],[17,19,23]])
    a=np.repeat(np.arange(3),w.sum(1))
    b=np.concatenate([np.repeat(np.arange(3),row) for row in w])
    t=np.where(b==2,375,101)
    t[-59:-51]=100
    r=flow(a,b,t)
    assert r['matrix']==w.tolist() and (r['wins'],r['losses'],r['net'])==(24,7,17)
    assert r['prior_timeout']['by']['100']==8
    assert r['prior_timeout']['median']==101 and r['prior_timeout']['n']==59
    r=flow(b,b,t)
    assert r['prior_timeout']['median'] is None and r['net']==0
    t[b==2]=374
    try:
        flow(a,b,t)
    except AssertionError:
        pass
    else:
        raise AssertionError('partial timeout should fail')


if __name__=='__main__':
    test()
    print('Every flip, accounting identity, 100-step boundary and timeout validity passed')
