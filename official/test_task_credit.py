"""Independent task arithmetic, reordering invariance and a uniform per-task burden."""
import sys
from pathlib import Path
import json
import numpy as np
from task_cost import allocation,run
from task_credit_stats import calc,run as audit
from stream_note import match


def test():
    rng=np.random.default_rng(78697)
    x=rng.uniform(20.,90.,(9,5,21))
    x[:,:,5:]*=.007
    y=calc(x)
    z,q=allocation(x)
    for i,a in enumerate(x):
        n=a[:,0].sum()
        m=a[:,4].sum()
        c=a[:,1].sum()/n
        d=a[:,18].sum()/m
        for j in range(2):
            v=a[:,j+2]/n
            g=a[:,j+19]/m
            global_net=((c+d)*(v-g)-c*v)/(c*v.sum())
            local=np.array([((a[t,1]/n+a[t,18]/m)*(v[t]-g[t])/(a[t,1]/n)-v[t])/v.sum()
                            for t in range(5)])
            np.testing.assert_allclose(y[0][i,-1,:,j],global_net,atol=1.e-12)
            np.testing.assert_allclose(z[i,:,j],[local[-1],local.sum(),(local-global_net).sum()],atol=1.e-12)
    np.testing.assert_allclose(calc(x[:,::-1])[0][:,:,::-1],y[0],atol=1.e-12)
    x[:,:,18]=x[:,:,1]*.01
    np.testing.assert_allclose(allocation(x)[0][:,2],0.,atol=1.e-12)
    x[0,1,1]=0.
    try:
        allocation(x)
    except AssertionError:
        pass
    else:
        raise RuntimeError('zero task cost')
    print('Global and local charges, covariance, task order, zero costs verified')


if __name__=='__main__':
    test()
    if len(sys.argv)>1:
        root=Path(sys.argv[1])
        stage=sys.argv[2]
        for name,fn in [('taskCredit',audit),('taskCost',run)]:
            match(fn(root,stage),json.loads((root/(name+'76'+stage+'.json')).read_bytes()))
        print('All raw blocks and reported intervals agree')
