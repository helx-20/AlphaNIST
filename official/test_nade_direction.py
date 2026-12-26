"""Check the null, an orthogonal effect and the three paired contrasts."""
from nade_direction import *


def check():
    s=np.array([3.,4.,0.])
    d=axis(s)
    rng=np.random.default_rng(1202)
    v=rng.normal(size=(96,3,3))
    n=rng.integers(25,69,96)
    y=np.stack([project(x,d) for x in v])
    # A nonzero success mean perpendicular to this direction remains undetectable here.
    shifted=v.copy()
    shifted[:,0,:]+=np.array([4.,-3.,12.])
    np.testing.assert_allclose(y,np.stack([project(x,d) for x in shifted]),atol=1.e-12)
    exact=statistics(n,y)
    def scalar(x):
        res=x[:,0]*.6+x[:,1]*.8
        return [res[0],res[1]+res[2],sum(res)]
    direct=np.array([scalar(x) for x in v])
    np.testing.assert_allclose(y,direct,atol=1.e-12)
    mean=direct.sum(0)/sum(n)
    pick=np.random.default_rng(SEED).choice(96,(REPS,96))
    table=np.array([direct[x].sum(0)/n[x].sum() for x in pick])
    width=table.std(axis=0,ddof=1)
    scale=np.percentile(np.max(abs(table-mean)/width,axis=1),95.)
    for j,k in enumerate(NAMES):
        a=exact['items'][k]
        np.testing.assert_allclose(a['value'],mean[j],atol=1.e-11)
        np.testing.assert_allclose(a['joint'],mean[j]+width[j]*scale*np.array([-1,1]),atol=1.e-11)
    for wrong in (n*0,n[:-1]):
        try:statistics(wrong,y)
        except AssertionError:pass
        else:raise AssertionError('bad sample')
    y[0,0]+=1.
    try:statistics(n,y)
    except AssertionError:pass
    else:raise AssertionError('not additive')
    print('Unit axis, orthogonal counterexample, variable episode counts and joint intervals checked')


if __name__=='__main__':
    check()
