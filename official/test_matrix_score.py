"""Test whole-episode ratios, lane aggregation, the q vs p denominators and identical policies."""
import numpy as np
from matrix_score import totals,POLICIES


def main():
    rng=np.random.default_rng(22)
    n=59
    v=rng.normal(size=(n,10,8))*.02
    e=rng.normal(size=v.shape)
    w=np.linspace(.4,2.2,n)
    t=np.arange(n)%5
    y=rng.integers(0,3,n)
    s=v.transpose(0,2,1)@v
    z=dict(w=w,task=t,y=y,s=s,x=e.transpose(0,2,1)@v)
    b=np.tile(np.eye(8),(5,1,1))
    rules=dict(zero=b*0.,two=b*2.,three=b*3.,b2=rng.normal(size=b.shape)*.18,b3=b*3.)
    r=totals(z,rules)
    for i,law in enumerate((w,np.ones(n))):
        for j,name in enumerate(POLICIES):
            d=np.einsum('nij,ntj->nti',rules[name][t],v)
            ratio=np.exp(.5*((e**2).sum((1,2))-((e-d)**2).sum((1,2))))
            u=ratio*law
            for k in range(5):
                pick=t==k
                a=[law,u,law*ratio**2,u**2,u*(y!=0),u*(y==1),u*(y==2),law*(d**2).sum((1,2))]
                np.testing.assert_allclose([x[pick].sum() for x in a],r['sums'][i][k][j],rtol=1.e-13)
            np.testing.assert_allclose(np.sort(u*(y!=0))[-10:],r['top'][i][j],rtol=1.e-13)
    assert sum(map(sum,r['counts']))==n
    for key,val in [('task',t+1),('w',w-1),('y',y+1),('s',s*300),('s',-s)]:
        try: totals(dict(z,**{key:val}),rules)
        except AssertionError: pass
        else: raise AssertionError(key)
    print('PASS raw Gaussian densities, task totals, zero/identical rules, two laws, top ten and rejected inputs')


if __name__=='__main__':
    main()
