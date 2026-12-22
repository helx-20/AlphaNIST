"""Check overlap, equality at cap, direction and paired transitions."""
import torch
from joint_limits import breakdown, switched


def test():
    cap=torch.arange(1,8).double()
    x=torch.zeros(5,7).double()
    x[0]=cap
    x[1,6]=-8
    x[2,2]=-4
    x[3,6]=10
    x[3,0]=2
    x[4,1]=3
    mask=torch.tensor([1,1,1,1,0],dtype=torch.bool)
    d=breakdown(x,cap,mask)
    assert d['n']==4 and d['any']==3 and d['only_seven']==1 and d['first_six']==2
    assert d['each']==[1,0,1,0,0,0,2] and d['positive'][6]==d['negative'][6]==1
    assert abs(d['excess'][6]-1/7)<1e-12
    y=x.roll(1,0)
    assert switched(x,y,cap)==[[0,0,1],[1,0,0],[0,1,2]]
    assert switched(x,x,cap)==[[1,0,0],[0,1,0],[0,0,3]]


if __name__=='__main__':
    test()
    print('JOINT_LIMITS_OK')
