"""Pure CPU checks for fair comparisons on frozen unbranched episodes."""
import numpy as np

from family_replay import fit,allocate,cohort


def main():
    cut=np.full(5,.1)
    counts=fit(np.array([14,14,34,34]),np.array([1,3,2,3]),np.array([1,1,0,1]),
               np.array([.7,.9,.5,.25,.3,.2,.4,.10,.1]),cut)
    assert sum(counts['requested'])==2 and sum(counts['actual'])==1
    assert counts['actual'][14]==1 and counts['actual'][34]==0
    np.testing.assert_allclose(counts['predicted'][14],.375)
    np.testing.assert_allclose(counts['factor'][14],np.sqrt(9/8.375))
    assert counts['factor'][34]<1 and counts['factor'][13]==1
    # Four fresh lanes of task four, three of task zero, and two competing sources.
    cells=np.array([[14,34,4,4,4,4,0,0,0,0]])
    age=np.array([[2,21,0,0,0,0,0,0,0,1]])
    prob=np.array([[.6,.6,.9,.9,.9,.9,.9,.9,.9,1.]])
    v,f=allocate(cells,age,prob,cut,1,0)
    assert v[0,0]==v.sum()==1 and f['available']==[0,0,0,0,1]
    v,f=allocate(cells,age,prob,cut,8,0)
    assert v[0,1]==v.sum()==1
    v,f=allocate(cells,age,prob,cut,32,0)
    assert v.sum()==0 and f['idle']==f['available']
    # Two full starts (including a missed one) and one excluded shorter follow-up.
    x=np.zeros((8,2,6),dtype=int)
    x[:,0,0]=np.repeat([0,1,2],[1,6,1])
    x[:,1,0]=np.repeat([3,4,5],[2,2,4])
    x[:,:,1]=x[:,:,0]
    x[:,0,2]=[0,0,1,2,3,4,5,0]
    x[:,1,2]=[0,1,0,1,0,1,2,3]
    x[[0,6],0,3]=1
    x[[1,3],1,3]=1
    x[6,0,4:]=1
    x[3,1,4:]=1
    cell=np.full((8,2),34)
    total,calc=cohort(x,cell,1,6)
    assert total['late'][34]==total['early'][34]==1
    v=np.zeros_like(cell)
    v[[2,6],0]=[3,1]
    v[5,1]=2
    initial,base=calc(v)
    assert sum(initial['copies'])==4 and sum(initial['frames'])==2
    assert initial['outcomes']['early']['selected'][34]==0
    a=initial['outcomes']['late']['start_near_grasped']
    assert a['first']['median']==5 and a['nearest']['median']==1
    v[:,0]=0
    v[3,1]=2
    new,_=calc(v,base)
    assert new['outcomes']['early']['gained'][34]==new['outcomes']['late']['lost'][34]==1
    assert new['outcomes']['early']['start_near_grasped']['added_nearest']['median']==1
    print('FAMILY_REPLAY_OK')


if __name__=='__main__':
    main()
