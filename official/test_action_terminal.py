from itertools import product
import numpy as np
from action_terminal import count,enabled,summarize,TERMS


def reject(fn,*args):
    try:
        fn(*args)
    except AssertionError:
        return
    raise AssertionError('invalid input accepted')


def test_outcome():
    counter=0
    for steps,bits in product((1,349,350,351,374,375),product((False,True),repeat=4)):
        flags=[*bits,steps==375]
        if not any(flags):
            continue
        for limit in (350,375):
            slot=counter%7
            tmp=count(np.array([slot]),np.array([flags]),np.array([steps]),limit)
            expected=np.zeros((7,5),int)
            col=3 if steps>limit else (2 if any(bits[:3]) else (1 if bits[3] else 3))
            expected[slot,[0,col,4]]=[1,1,min(steps,limit)]
            np.testing.assert_array_equal(tmp,expected)
            counter+=1
    assert counter==182
    z=np.array([0])
    f=np.array([[False,False,False,False,True]])
    reject(count,z,f,np.array([350]),375)
    reject(count,z,~f,np.array([375]),375)
    reject(count,z,~f,np.array([0]),350)
    reject(count,z,f,np.array([375]),300)
    reject(count,z,f.astype(int),np.array([375]),375)
    reject(count,z,np.zeros_like(f),np.array([200]),350)
    reject(count,z+7,f,np.array([375]),375)


def test_rates():
    x=np.array([[10,1,7,2,800]]+[[5,4,1,0,200]]*6)
    y=np.array([[20,2,7,11,4600]]+[[5,3,0,2,900]]*6)
    z=np.array([[20,4,9,7,4700]]+[[5,3,1,1,925]]*6)
    data=summarize(x,y,z)
    assert np.isclose(data['at_test_mix'][1],(20*.7+30*.2)/50)
    np.testing.assert_allclose(data['training'],[25/40,13/40,2/40,2000/40])
    np.testing.assert_allclose(data['test'],[22/50,15/50,13/50,10250/50])
    assert np.isclose(data['short_at_train_mix'][1],.35/4)
    reject(summarize,x,y,z*2)
    lines=[f'| {i} | {key} | {i==0} |' for i,key in enumerate(TERMS)]
    enabled(lines*2,2)
    reject(enabled,lines[:-1],1)
    reject(enabled,lines*2,1)


if __name__=='__main__':
    test_outcome()
    test_rates()
    print('RJ45 terminal priority, 182 boundaries and mixtures verified')
