"""A slot that straddles a change must use the weight at its own reset."""
import numpy as np
from task_shares import audit
from test_seed_selection import reject


if __name__=='__main__':
    task=np.arange(5)
    laws=np.array([[.2]*5,[.1,.2,.1,.1,.5]])
    rows=np.array([[5,0,0,5,1,0,0],[10,0,4,5,3,0,1],[12,0,0,2,0,0,2]],np.int32)
    rows[:,5]=np.array([1.,.4,2.],np.float32).view(np.int32)
    raw=np.zeros((5,4),int)
    raw[0]=[7,1,0,0]
    raw[4]=[5,1,1,1]
    draws=np.array([2,0,0,0,1])
    def run():
        return audit(rows,laws,[0,5],task,raw,draws)
    z=run()
    assert z[0].sum()==3 and z[1].sum()==12
    np.testing.assert_allclose(z[5:][:,[0,4]],[[3.,.4],[9.,2.]])
    rows[0,5]=rows[2,5]
    reject(run)
    rows[0,5]=np.float32(1.).view(np.int32)
    rows[0,6]=rows[1,6]
    reject(run)
    rows[0,6]=0
    draws[0]=1
    reject(run)
    print('TASK_SHARES_OK')
