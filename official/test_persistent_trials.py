"""Group repeat observations by the same starting slot and count other trials only once."""
from copy import deepcopy
import numpy as np
from persistent_trials import group,cluster,same_slot


def test():
    sid=np.array([12,12,12,35,35,37,100])
    first=np.array([0,2,0,3,0,0,0])
    np.testing.assert_array_equal(same_slot(sid,first==0),[2,2,2,1,1,1,1])
    y=np.array([[5,5,5],[4,4,4],[0,1,0],[1,1,1],[0,0,0],[5,2,4],[0,0,0]])
    n=np.array([[27,28,29],[375,375,375],[7,1,9],[1,1,1],[5,6,7],[10,12,375],[3,4,5]])
    next_y=np.array([[0,2,0],[1,2,1],[0,0,1],[1,2,4],[1,0,0],[0,0,0],[1,1,1]])
    t=np.array([1,1,1,2,2,3,4])
    m=(y>0).all(1)
    g=group(m,sid,y,n,np.array([0,0,-1,0,-1,2,-1]),t,t,next_y)
    assert (g['n'],g['slots'],g['exact'],g['exact_step'],g['within8'])==(4,3,3,2,3)
    assert g['other']==[1,0,0,3] and g['again']==[2,1,2] and g['next_slots']==4
    a=dict(id=1,initial=5,t=1,tag=2,w=0,other=2,passed=[1,0,1],next=[0,2,0],
           next_other=[1,1,0],code=[5,5,5],n=[27,28,29])
    b=dict(a,id=2,code=[4,4,4],n=[375,375,375],next=[1,2,1],next_other=[2,1,1])
    rows=[a,b]
    q=cluster(rows)
    assert len(q)==1 and q[0]['newer']==[2,1,1] and q[0]['total']==3 and q[0]['tested']==2
    for k,v in [('next_other',[1,1,1]),('code',[4,4,0]),('n',[375,214,375]),
                ('other',1),('t',0),('tag',0),('passed',[1,1,1]),('w',1),('next',[1,5,1]),('id',1)]:
        fail=deepcopy(rows)
        fail[1][k]=v
        try:
            cluster(fail)
        except AssertionError:
            continue
        raise AssertionError(k)
    print('Other trials, duplicate slots, disjoint masks and ten invalid rows OK')


if __name__=='__main__':
    test()
