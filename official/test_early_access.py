"""Boundaries for early ranks, horizons and risk-standardized expectations."""
import numpy as np
from early_access import select,sharp,collapse


def main():
    assert select(np.array([1.,2.,2.]),np.array([0,1,2]),2).tolist()==[1,2]
    assert select(np.ones(5),np.arange(5),0).size==0
    assert sharp(np.array([31,32,33,1]),np.array([1,1,1,0],bool)).tolist()==[True,True,False,False]
    a=np.zeros((3,4,2,160,2))
    a[0,0,0,0]=[2,8]
    a[0,0,0,20]=[9,1]
    a[0,1,0,0]=[0,3]
    a[0,1,0,20]=[1,0]
    b=collapse(a)
    np.testing.assert_allclose(b[0,1,0,0,0],[4,3,2.5])
    print('age-standardized expectation, ties and 32-step boundary OK')


if __name__=='__main__':
    main()
