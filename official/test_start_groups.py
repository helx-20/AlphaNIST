"""Check shared prefixes, rank-local roots and first-five cutoffs."""
import numpy as np

from start_groups import N,charges,reduce_cells,group,actual_starts
from start_rates import parts


def rejects(f):
    try:
        f()
    except AssertionError:
        return
    raise AssertionError('invalid grouped record')


def run():
    # One root has an early safety failure and a pure timeout. Another fails at action six.
    slots=np.array([0,12,34,14],int)
    a=np.array([[4*N+9,0,1,1,.5,.55,0],
                [6*N+2,N+2,3,1,1.,1.01,0],
                [349*N,0,1,0,.5,.45,1]],float)
    rec=charges(a,slots)
    # The other worker has the same local IDs. Its root contributes a separate square.
    b=a[:1].copy()
    b[:,5]=2
    extra=charges(b,slots)
    total={k:v+extra[k] for k,v in rec.items()}
    total['done']=group(np.array([12,12,12,14,14]))
    m=reduce_cells(total)
    z=m['by_tag'][2]
    assert z==m['all'] and z['roots']==3 and z['failed']==4 and z['early']==2
    assert z['safety']==3 and z['timeout']==1 and z['done']==5
    e=np.array([.55,.45,1.01],np.float32).astype(float)
    mass=e.sum()+2
    square=(e[0]+e[1])**2+e[2]**2+4
    assert z['mass']==mass and abs(z['square']-square)<1.e-12
    assert abs(z['ess']-mass**2/square)<1.e-12
    assert m['by_tag'][6]['ess']==0. and m['cells'][12]['roots']==2
    rejects(lambda:group(np.array([35])))
    for i,j,x in [(0,2,3),(0,3,0),(0,2,-1),(0,5,0),(2,0,350*N),(0,1,6*N),(1,2,.5)]:
        broken=a.copy()
        broken[i,j]=x
        rejects(lambda:charges(broken,slots))
    # First cell changes only exposure. Second cell changes only the rate.
    x=[dict(steps=4,failed=1),dict(steps=5,failed=1),dict(steps=10,failed=5)]
    y=[dict(steps=8,failed=2),dict(steps=5,failed=2),dict(steps=6,failed=1)]
    pieces=lambda a,b:parts(a,b,'failed',lambda i:i)
    m=pieces(x,y)
    assert m['groups'][0]['rate']==0 and m['groups'][0]['allocation']==1
    assert m['groups'][1]['rate']==1 and m['groups'][1]['allocation']==0
    assert m['totals']['net']==-2
    assert parts(x,y,'failed',lambda i:0)['totals']['allocation']==0
    for k,v in m['totals'].items():
        assert abs(pieces(y,x)['totals'][k]+v)<1.e-12
    rejects(lambda:pieces(x,[dict(steps=0,failed=0)]+y[1:]))
    # Four real starts in three cells. Two fresh draws replaced and one not consumed.
    cells=np.array([0,2,2,7,11])
    made=group(cells[[0,1,2,3,3,4,0]])
    drop=np.array([[12,3,1],[15,4,5]])
    end=np.array([[12,0,1],[13,2,3],[14,0,1],[15,1,2],[16,4,0],[17,2,3]])
    tail=np.array([0])
    info=dict(starts=4,copies=2,final_unused=1)
    def check(x=drop,y=tail,z=end):
        return actual_starts(cells,made,group(np.array([2,7])),x,y,z,info)
    np.testing.assert_array_equal(check()['starts'],group(np.array([0,2,2,7])))
    rejects(lambda:check(y=np.array([1])))
    rejects(lambda:check(x=np.array([[12,3,1],[15,-1,5]])))
    bad=end.copy()
    bad[2,2]=2
    rejects(lambda:check(z=bad))
    print('START_GROUPS_OK')


if __name__=='__main__':
    run()
