import itertools
import numpy as np
from freeze_stats import joint,trace_resample,signal

def test():
    rng=np.random.default_rng(8601)
    n=5
    x=rng.standard_normal((n,4))
    y=x*.5+rng.normal(size=x.shape)
    d=y-x
    a,b,c=x@x.T,y@y.T,d@d.T
    # Exact expectation over all n^n bootstrap samples.
    order=np.array(list(itertools.product(range(n),repeat=n)))
    w=np.eye(n)[order].sum(1)
    series=[]
    for z,k in ((x,a),(y,b),(d,c)):
        v,u=trace_resample(k,w)
        series.append((v,u))
        np.testing.assert_allclose(v,np.var(z[order],axis=1,ddof=1).sum(1),atol=1.e-12)
        np.testing.assert_allclose(u.mean(),np.square(z.mean(0)).sum(),atol=1.e-12)
        np.testing.assert_allclose(v.mean(),np.var(z,axis=0).sum(),atol=1.e-12)
        np.testing.assert_allclose(signal(z)['variance'],np.var(z,axis=0,ddof=1).sum())
    actual=series[1][0]-series[0][0]+series[2][1]
    np.testing.assert_allclose(actual.mean(),np.var(y,axis=0).sum()-np.var(x,axis=0).sum()+c.mean())
    e=joint(a,{'copy':(a,a*0),'scale':(4*a,a),'shift':(b,c)})
    assert e['rows']['copy']['interval']==[0.,0.] and e['radius']>0
    assert e['rows']['scale']['candidate']==4*e['rows']['copy']['control']
    print('3125 ordered resamples and paired interval centers OK')

if __name__=='__main__':
    test()
