"""Pairwise signs and shared repeated-slot contributions are separate conditions."""
import numpy as np
from replica_metric import outcome


def test():
    slots=np.broadcast_to(np.array([0,0,1,2,2,3]),(5,5,6))
    y=np.zeros((2,2,*slots.shape),dtype=bool)
    y[:,1]=True
    data=outcome(y,slots,100)
    assert data['passed'] and data['ci']['macro']['interval']==[100.,100.]
    y[1,1]=False
    data=outcome(y,slots,100)
    assert not data['passed'] and data['ci']['macro']['interval']==[50.,50.]
    y[1,0]=True
    data=outcome(y,slots,100)
    assert not data['passed'] and data['ci']['macro']['interval']==[0.,0.]
    y[:]=False
    y[:,1,0,0,0]=True
    data=outcome(y,slots,100)
    assert all(p['net']>0 for p in data['pairs']) and not data['passed']
    assert data['ci']['macro']['interval'][0]==0
    a=data['pairs'][0]
    assert a['ci']==data['ci'] and a['won']==1 and a['lost']==0


if __name__=='__main__':
    test()
    print('joint training pair statistic passed')
