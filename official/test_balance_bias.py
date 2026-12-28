"""Compare Jensen numerator and signal projections to explicit paired pool means."""
import numpy as np
from balance_bias import family,summary


def test():
    x=np.random.default_rng(75).normal(size=(18,2,3,4,9))
    x+=np.linspace(1.,2.,9)
    x[:,:,2]=x[:,:,0]*.8+.2*x[:,:,2]
    m=x.mean(3)
    d=m@m.transpose(0,1,3,2)
    o=m@m.sum(0).transpose(0,2,1)-d
    w=x.var(3).sum(-1)
    val=family(d,o,w)
    result=summary([dict(self=a,other=b,within=c) for a,b,c in zip(d,o,w,strict=True)])
    assert result[0]>1.5
    for n in range(len(m)+1):
        z=m[:,0] if n==0 else np.delete(m[:,0],n-1,axis=0)
        a=np.mean([p@q.T for i,p in enumerate(z) for j,q in enumerate(z) if i!=j],axis=0)
        for j,k in enumerate('CR'):
            s=z[:,2]-z[:,j]
            v=(s*s).sum(-1).mean()
            np.testing.assert_allclose(val[k+'_abs'][n],v)
            np.testing.assert_allclose(val[k+'_norm'][n],100*np.sqrt(v/a[j,j]))
            np.testing.assert_allclose(val[k+'_projection'][n],100*(a[2,j]/a[j,j]-1.),atol=1.e-11)
            if n==0:
                np.testing.assert_allclose(result[2][j],s.mean(0)@s.mean(0))


if __name__=='__main__':
    test()
    print('cross-product identity and paired Jensen bound passed')
