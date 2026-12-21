"""Check flag precedence and paired changes, including repeated initial slots."""
import numpy as np
from matched import compare
from paired_causes import labels,pairs


def test():
    flags=np.array([[0,0,0,1,0],[1,0,0,1,1],[0,1,0,1,0],[0,0,1,0,1],
                    [0,0,0,1,1],[0,0,0,0,1]])
    assert labels(flags).tolist()==[0,1,1,1,0,2]
    a=np.tile(labels(flags),(5,1))
    b=np.tile([0,0,2,0,1,2],(5,1))
    slots=np.tile([0,0,1,1,2,3],(5,1))
    success=compare((a==0).astype(int),(b==0).astype(int),slots)
    d=pairs(a,b,slots,success)
    assert d['outcomes']==[[5,5,0],[10,0,5],[0,0,5]]
    assert np.allclose(d['change_in_failure_pp']['safety']['pp'],-100/3)
    assert np.allclose(d['change_in_failure_pp']['timeout']['pp'],100/6)
    try:
        pairs(b,a,slots,success)
    except AssertionError:
        pass
    else:
        raise AssertionError('Swapped success directions accepted')


if __name__=='__main__':
    test()
    print('PASS')
