import math
import numpy as np
from dense_rarefy import chance,report


def test():
    n,f,k=np.asarray([(n,f,k) for n in range(31) for f in range(n+1) for k in range(n+1)],np.int64).T
    y=chance(n,f,k)
    np.testing.assert_allclose(y,[1-math.comb(n-f,k)/math.comb(n,k) for n,f,k in zip(n,f,k)],atol=1e-14)
    np.testing.assert_array_equal(y,chance(n,k,f))
    q=report((n,f),(n,k),n%3,n%5)
    assert q['difference_from_sampling']==0
    z=report((n,f),(k,k//2),n%3,n%5)
    assert abs(z['delta']-z['matched_delta']-z['difference_from_sampling'])<1e-10
    print(len(n),'equal-count probabilities, symmetry, strata and decomposition passed')


if __name__=='__main__':
    test()
