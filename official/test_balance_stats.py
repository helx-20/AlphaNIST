import numpy as np
from balance_stats import split,summary,metrics,simultaneous


def test():
    g=np.random.default_rng(38).normal(size=(23,2,3,4,13))
    m=g.mean(3)
    d=m@m.swapaxes(-1,-2)
    o=m@m.sum(0).swapaxes(-1,-2)-d
    w=np.mean(((g-m[:,:,:,None])**2).sum(-1),axis=-1)
    t,b,p=split(d,o,w)
    for j in range(24):
        a=g if j==0 else np.delete(g,j-1,axis=0)
        x=a.mean(3)
        np.testing.assert_allclose(t[j],np.var(x,ddof=1,axis=0).sum(-1))
        np.testing.assert_allclose(b[j],np.var(a,axis=3).sum(-1).mean(0))
        face=x.sum(0)
        right=face@face.swapaxes(-1,-2)-(x@x.swapaxes(-1,-2)).sum(0)
        np.testing.assert_allclose(p[j],right/len(x)/(len(x)-1),atol=1e-12)
    r=summary(d,o,w)
    assert r['n']==23 and not any(r['passed'].values()) and len(r['rows'])==18
    for h in ('sweep','mini'):
        for k in ('BC','BR'):
            a=h+'_'+k+'_'
            eq=lambda s:r['rows'][a+s]['point']
            assert abs(eq('mse')-eq('variance')-eq('bias2'))<1e-10
        z=r['pieces'][h]
        assert (z['observed_within_cut_pct']>z['required_within_cut_pct'])==(r['rows'][h+'_BR_mse']['point']< -50)
    rows=metrics(t,b,p)
    for k in rows:
        if '_B' in k and (k.endswith('variance') or k.endswith('mse')):
            rows[k]-=10000
    assert all(simultaneous(rows)['passed'].values())
    rows['mini_BR_mse']+=20000
    assert simultaneous(rows)['passed']=={'sweep':True,'mini':False}
    print('23 delete-one covariance checks and separate gates passed')


if __name__=='__main__':
    test()
