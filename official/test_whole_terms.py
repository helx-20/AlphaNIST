"""Check against direct batch vectors and the nonnegative boundary."""
import numpy as np
from whole_terms import decompose,analyze,ARMS
from whole_stats import draw


def run():
    rng=np.random.default_rng(439)
    mats={}
    w=draw(10,30)
    for j,m in enumerate(ARMS):
        v=rng.normal(size=(2,3,10,19))
        v[:,2]+=(j-1)*v[:,0]
        g=mats[m]=np.einsum('baix,bcjx->baicj',v,v)
        data,fit=decompose(g,w)
        for r in range(len(data)):
            t,f,h=np.stack([a[:,np.repeat(np.arange(10),b.astype(int)),:] for a,b in zip(v,w[:,r])],axis=1)
            def var(z):
                return z.var(axis=1,ddof=1).sum(1).mean()
            vv=var(t)
            a=var(f-.5*h)-var(f)
            b=var(t-.5*h)-vv
            c=var(t-h)-var(t+h)
            np.testing.assert_allclose(data[r],[var(f)/vv,a/vv,(b-a)/vv,b/vv,a/var(f),c/(2*vv)],atol=1.e-12)
            if r==0:
                assert (j!=0 or fit['beta']==0.) and (j!=2 or fit['beta']>0.)
                np.testing.assert_allclose(var(t-fit['beta']*h)/vv-1.,fit['change'],atol=1.e-12)
                assert all(fit['change']<=(var(t-y*h)/vv-1.)+1.e-12 for y in np.arange(0.,3.,.05))
    assert analyze(mats,200)['family']==18
    print('Direct bootstrap trace identities, constrained optimum and joint family OK')


if __name__=='__main__':
    run()
