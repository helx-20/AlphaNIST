"""Exact three-vector identity, rank order, accounting, no-change cases, and ratio checks."""
from itertools import product
import numpy as np
from triple_stats import totals,CAP,AXES,extra,optimum,fit,values,audit,verify,selection,WIDTH


def algebra():
    rng=np.random.default_rng(7763)
    for n in (1,3,25):
        z=rng.normal(size=(800,3,n))
        w=rng.normal(size=(800,3,n))
        g=np.stack([((z[:,a]-z[:,b])*(w[:,a]-w[:,b])).sum(1)/4.
                    for a,b in [(0,1),(0,2),(1,2)]],1)
        for s in (0.,.12,.25,1./3.,.5):
            weights=np.array([.5-.5*s,.5-.5*s,s])
            cost=(z*w).sum(2)@weights-(np.einsum('bkd,k->bd',z,weights)*np.einsum('bkd,k->bd',w,weights)).sum(1)
            np.testing.assert_allclose(extra(g[:,0],g[:,1:].mean(1),s),cost-g[:,0],atol=2.e-13)
    for a,i in product((-5.,0.,.3,.5,1.,2.,3.,10.),repeat=2):
        s=optimum(a,i)
        assert 0.<=s<=.5
        assert extra(a,i,s)+1.e-14>=extra(a,i,np.linspace(0.,.5,5001)).max()
    assert optimum(1.,1.)==1./3. and optimum(1.,0.)==0. and optimum(-2.,0.)==.5
    assert optimum(0.,0.)==0.
    print('3-path cross-center identity and constrained optimum passed')


def limits():
    for n in range(33):
        f=2*n
        lane=np.arange(n)[::-1]
        v=np.ones(n)
        for k,ids in zip(CAP,selection(lane,v,f)):
            np.testing.assert_array_equal(lane[ids],np.arange(min(k,n)))
        for extra_fresh in (0,1,3,12,64):
            x=totals(lane,v,f+extra_fresh,np.ones((n,3)),np.ones((n,3,2)))
            assert x[-1,0]==n and x[-1,8]==min(n,extra_fresh//2,32-n)
            for k,t in zip(CAP,x):
                assert t[6]==(min(k,n)>extra_fresh//2)
                assert t[7]==(n+min(k,n)>32)
                assert t[1]==min(k,n)
    print('stable ties and simultaneous fresh-lane limits passed')


def fake(q):
    rng=np.random.default_rng(1918)
    cases=[]
    for _ in range(288):
        t=rng.integers(2,6,(20,3))
        score=np.arange(20)+1.
        z=rng.uniform(.8,1.2,(20,3,2))
        z[-1]*=q
        f=totals(np.arange(20),score,40,t,z)
        base=np.r_[100.,6000.,1000.,1100.,200.,
                   .5*t[:,:2].sum(),z[:,0].sum(0),
                   (t.sum()+t[:,2].sum())/4.,z[:,1:].sum((0,1))/2.,
                   .5*t[:,[0,2]].sum(),z[:,1].sum(0)]
        cases.append(np.r_[base,f.ravel()])
    return np.stack(cases)


def audit_fake():
    for factor in (.1,6.):
        x=fake(factor)
        assert x.shape==(288,WIDTH)
        verify(x)
        p=fit(x[:96])
        z=audit(x[96:],p)
        assert z['family']==20 and z['defined']>=18
        choice=p['choice']
        if factor<1.:
            assert choice['k']==0 and not z['passed']
            assert z['values']['weight']['raw']['joint'] is None
        else:
            assert choice['k']==1 and z['passed']
        total=x[96:].sum(0)
        rates=values(total[None,:],p)[0]
        for j,axis in enumerate(AXES):
            first=z['values']['ab'][axis]['value']
            assert abs(first-((total[1]/total[0]+total[5]/total[4])*(total[2+j]/total[0]-
                        total[6+j]/total[4])/(total[1]*total[2+j]/total[0]**2)-1.))<1.e-12
            assert abs(rates[-3,j]-first-(rates[0,j] if choice['k'] else 0.))<1.e-12
        broken=x.copy()
        broken[1,8]+=1.
        try:
            verify(broken)
        except AssertionError:
            pass
        else:
            raise AssertionError('unmatched charge passed')
    print('zero preference, third path gain, denominator and corruption checks passed')


if __name__=='__main__':
    algebra()
    limits()
    audit_fake()
