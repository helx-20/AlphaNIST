"""Verify signs at each reference, including the uniform baseline."""
import numpy as np
from catalog_suite import METHODS_ALL,METHODS,AGES,compare_all,label


def test():
    unique={label(m,t) for t in AGES for m in METHODS_ALL}
    assert len(unique)==45
    rng=np.random.default_rng(102400)
    shape=(5,5,81)
    x={}
    slots=rng.integers(0,41,shape)
    for i,k in enumerate((*METHODS_ALL,'adaptive54')):
        y=rng.integers(0,3,shape)
        y[:,:,:3*i]=0
        x[k]=np.stack((y,np.where(y==2,375,46)))
    data=compare_all(x,slots,100)
    assert len(data['pairs'])==21
    for k in METHODS_ALL:
        if k=='flatplain':
            continue
        a=data['pairs'][k+'_minus_flatplain']['outcomes']['clean']
        predicted=(x[k][0]==0).astype(int)-(x['flatplain'][0]==0)
        assert a['by_task']==predicted.sum((0,2)).tolist()
        assert a['net']==predicted.sum()
    for k in METHODS:
        arm=k+'_minus_adaptive54'
        assert data['pairs'][arm]['candidate']==k
    print('PASS catalog contrasts')


if __name__=='__main__':
    test()
