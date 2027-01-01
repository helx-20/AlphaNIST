"""Explicit exhaustive enumeration of task and episode choices on four labels per scale."""
import itertools
import numpy as np
from fine_residual import summary,analyze,SCOPES

def test_codes():
    for n in (3,5):
        combos=list(itertools.product(range(4),repeat=n))
        out=summary(np.asarray(combos))
        assert out['all_fail']==3**n and out['same']==[1]*3
        assert out['mixed']==3**n-3
        for i,c in enumerate(out['pattern']):
            assert c==3**bin(i).count('1')

def test_limit():
    data=np.ones((5,5,4096,5),dtype=np.int8)
    for i in range(5): data[:,i,:,i]=0
    d=analyze(data)
    assert d['all']['task_best']==0 and d['all']['whole']['best']==81920
    assert d['near']['task_best']==40960 and d['near']['whole']['all_fail']==40960
    data[:,:,:,0:5]=0
    for g in analyze(data).values(): assert g['task_best']==0==g['whole']['all_fail']

if __name__=='__main__':
    test_codes()
    test_limit()
    print('PASSED 4^3, 4^5 and two constructed task extremes')
