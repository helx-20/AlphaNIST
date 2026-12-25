"""Check the midpoint identity for both scales, zero cells and all duration boundaries."""
import numpy as np
from moment_origin import split

if __name__=='__main__':
    slot=np.array([0]*7+[2,1],np.int64)
    steps=np.array([1,2,5,6,8,32,33,128,350])
    z=dict(slot=slot,steps=steps,values=np.arange(18).reshape(-1,2)-2.)
    q=np.array([.2,.2,.6])
    u=np.array([.4,.3,.3])
    x=np.column_stack([q,q,q,u,u])
    t=np.arange(3)
    out=split(z,x,t,t==0,4)
    assert out['low']['length']==[1,2,2,1,1,0]
    assert out['total']['length']==[1,2,2,1,2,1]
    assert out['tag'][3]['draws']==0 and out['low_by_tag'][1]['steps']==0
    for j in range(2):
        base=z['values'][:,j]
        ratio=u[slot]/q[slot]
        y=(steps@ratio)*(base@(1/ratio))/(steps.sum()*base.sum())-1
        np.testing.assert_allclose(sum(sum(np.array(x['budget'])[:,j]) for x in out['tag']),y)
    print('checked tag decomposition, all boundaries, empty subsets and symmetric cost attribution')
