"""CPU tests for first completed visits across both devices, timing and exact matching."""
import numpy as np
from early_visit import INF,visit,combine,panel,standard

def insist(fn):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError('accepted wrong record')

def test_first():
    # Two lanes. Interlaced endings at 8,9,32,33. Slot 0 ends successfully first.
    rows=np.array([[0,0],[1,1],[2,2],[17,0],[19,1],[20,1],[83,3],[86,2]])
    # start key 0 succeeds at 0, key1 safety at 15 (8 steps), key2 at 18 (9),
    # key17 at 17 (one), key19 at81 (32), key20 at84 (33).
    d=dict(prior=np.zeros(5),end=np.array([15,17,18,81,84]),slot=np.array([1,0,2,1,1]),
           length=np.array([8,1,9,32,33]),safety=np.ones(5,int))
    counts=np.array([[0,2,1,1],[0,3,3,3],[0,1,1,1],[0,0,0,0]])
    a=visit(rows,d,counts,0,43,2)
    assert a[0].tolist()==[[2,1,0,0,0],[3,1,1,1,0],[1,0,1,0,0],[0]*5]
    assert a[1].tolist()==[0,1,4,INF] and a[2].tolist()==[0,1,2,-1]
    b=visit(rows,d,counts,1,43,2)
    assert b[1].tolist()==[2,3,6,INF]
    assert combine(b,a)[2].tolist()==a[2].tolist()
    b[1][2]=3
    b[0][2]=[1,0,0,0,1]
    b[2][2]=4
    assert combine(a,b)[2].tolist()==[0,1,4,-1]
    insist(lambda:combine(a,a))
    insist(lambda:visit(rows,{**d,'prior':np.ones(5)},counts,0,43,2))
    insist(lambda:visit(rows,d,counts+1,0,43,2))

def test_groups():
    h=np.array([[8,0,0,2,0],[8,0,2,0,0],[8,1,0,0,1],[8,2,0,0,0],[9,1,1,0,0],
                [2,2,0,0,0],[5,0,0,0,0],[8,0,2,0,0]])
    first=np.array([0,1,0,2,1,0,4,-1])
    a=np.array([[2,1,0,0,0],[3,1,0,0,0],[1,0,0,0,0],[2,1,1,0,0],[1,1,0,0,0],
                [2,0,1,0,0],[1,0,0,0,1],[0]*5])
    task=np.array([0,0,0,1,0,1,1,0])
    v=panel(task,h,a,first,np.array([1,2,2,1,2,0,0,1]))
    s=v['matched'][-1]
    assert s['slots']==[1,2] and s['first']==[0,.5]
    np.testing.assert_allclose(s['equal_slot'],[.5,1/6])
    assert v['groups'][-1][-1]['unseen']==1
    assert v['groups'][-1][-1]['first']==[7,2,1,0,1]
    assert v['groups'][-1][-1]['all']==a.sum(0).tolist()
    assert v['groups'][-1][1]['slots']==v['groups'][-1][0]['slots']==1
    assert v['groups'][-1][4]['slots']==4 and v['groups'][-1][5]['slots']==5
    h[2,0]+=1
    s=standard(task,h,a,first)[-1]
    assert s['slots']==[1,1] and s['first']==[0,1]

if __name__=='__main__':
    test_first()
    test_groups()
    print('early visit checks passed')
