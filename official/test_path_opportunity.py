import numpy as np
from path_opportunity import group,compare


def test():
    p=np.zeros((9,150))
    p[:,34]=1.
    p[:,30]=[0,.10,.11,0,0,.01,.0086,.01,.007]
    p[5:,28]=.005
    z=group(p,np.array([0,1,3,5,7,9]),np.ones(5,int))
    assert z[1].tolist()==[0,1,2,3,4]
    rows=[]
    for t in range(5):
        rows.extend([[t,t,20,0,2,2,-1],[t,t,20,0,2,4,12],[t,t,6,2,2,1,-1]])
    a=compare(np.array(rows))['all']
    assert a['mixed_slots']==a['repeat_success_slots']==5
    assert a['difficulty'][2]==[[5,5,2.5],[5,5,2.5]]
    assert a['marked_success_in_last8']==0
    print('PATH_OPPORTUNITY five opportunity groups and same-slot success pairs')


if __name__=='__main__':
    test()
