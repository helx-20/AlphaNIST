"""Direct normalization of individual dense vectors versus stored pooled moments."""
import numpy as np
from balance_rate_stats import adjust


def verify(fixed=False):
    g=np.random.default_rng(7187)
    x=g.standard_normal((11,3,4,2,7))+1.
    a=g.uniform(.1,.2,(11,3,4,2,20))
    if fixed:
        a.fill(.15)
    rates=a.sum(-1)
    f=3./rates.mean((2,3))
    rows=[]
    grams=[]
    m=x.mean((2,3))
    z=x*f[:,:,None,None,None]
    c=z.mean((2,3))
    norm=lambda b:np.sum(b**2,axis=-1)
    for i in range(len(x)):
        v=x[i]
        s=v.mean(2)
        rows.append(dict(index=i,rates=a[i].mean((1,2)),self=m[i]@m[i].T,
                         other=m[i]@(m.sum(0)-m[i]).T,order=norm(v[:,:,0]-v[:,:,1]).mean(1)/2,
                         dispersion=norm(s-m[i,:,None]).mean(1),second=norm(v).mean((1,2))))
        grams.append(dict(index=i,rates=rates[i],factor=f[i],other=c[i]@(c.sum(0)-c[i]).T))
    t,extra=adjust(rows,grams,3.)
    for skip in range(-1,len(x)):
        take=np.arange(len(x))!=skip
        cross=np.mean([p@q.T for i,p in enumerate(c[take]) for j,q in enumerate(c[take]) if i!=j],axis=0)
        v=norm(z[take]).mean((0,2,3))-cross.diagonal()
        for k,s in enumerate('CR'):
            u=t['B'+s+'_variance'][skip+1]
            np.testing.assert_allclose(u,100*(v[2]/v[k]-1),atol=1e-11)
            bias=cross[2,2]-2*cross[2,k]+cross[k,k]
            np.testing.assert_allclose(t['B'+s+'_mse'][skip+1],u+100*bias/v[k],atol=1e-11)
            if fixed:
                np.testing.assert_allclose(t['B'+s+'_gap'][skip+1],0,atol=1e-11)
    grams[0]['factor'][1]*=.99
    try:
        adjust(rows,grams,3.)
    except AssertionError:
        return
    raise AssertionError('wrong factor accepted')


if __name__=='__main__':
    verify()
    verify(True)
    print('pooled rate, full-vector and constant-rate controls passed')
