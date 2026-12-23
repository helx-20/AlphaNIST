import numpy as np
from slowdown import transition,block,outcomes


def test():
    lengths=np.array([8,7,375,30,375])
    flags=np.array([[0,0,0,1,0],[0,1,0,1,0],[0,0,0,0,1],[1,0,0,0,0],[0,0,0,1,1]])
    z,assembly=outcomes(flags,lengths)
    assert z.tolist()==[0,1,2,1,0] and assembly.sum()==3
    assert transition(z,z[::-1])==[[2,0,0],[0,2,0],[0,0,1]]
    y=np.zeros((2,5,6),dtype=int)
    y[0,4,1:3]=2
    y[1,4,2:4]=2
    y[0,0,4]=1
    t=np.where(y==2,375,50)
    t[:,4,0]=60
    b=block(y,t,y==0,np.array([0,1,1,2,3,4]))
    assert b['both_new_timeout']==b['shared_new_timeout_slots']==1
    assert b['always_clean']==2 and b['ordinary']['net_time']['mean']==5
    assert b['split']['endpoint'][0]==[4,0,2] and b['ordinary']['new_timeout_slots']==1


if __name__=='__main__':
    test()
    print('SLOWDOWN_OK')
