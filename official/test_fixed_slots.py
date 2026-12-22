import numpy as np
from fixed_slots import split


def test_counts():
    counts=np.array([[55,4,3,2],[1,1,1,1],[32,2,0,0]])
    rows=np.array([[2,1,0,1,.5,.45,0],[3,1,0,1,.5,.45,1],
                   [4,2,0,0,1.,1.,1],[6,8,1,1,4/3,1.4,1]])
    z=split(counts,rows,np.array([True,False,False]))
    assert z['fixed']['clean']==1 and z['other']['steps']==33
    u=z['fixed']['collection']
    assert u['events']==3 and u['roots']==2 and u['mass']==u['root_ess']==2
    assert z['all']['loss']['slots']==2 and z['other']['loss']['root_ess']==1
    np.testing.assert_allclose(z['fixed']['loss']['root_sq'],.9**2+1)
    z=split(counts,rows,np.array([False,False,True]))
    assert z['fixed']['loss']['root_ess']==0 and z['fixed']['clean']==2
    for k,value in [(1,1),(2,0),(4,0),(5,-1)]:
        bad=rows.copy()
        bad[-1,k]=value
        try:
            split(counts,bad,np.array([True,False,False]))
        except AssertionError:
            continue
        raise ValueError('accepted invalid row')


if __name__=='__main__':
    test_counts()
    print('FIXED_SLOTS_OK')
