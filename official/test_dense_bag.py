"""All duplicates are scored like the original start, and have the same p/q."""
import numpy as np,torch
from dense_bag import probability,tally,REPEATS
from pool_catalog import score_table


def tests():
    rng=np.random.default_rng(971)
    for size in [10,37,521]:
        task=np.arange(size)%5
        n=rng.integers(0,350,size)
        f=rng.binomial(n,.07)
        n[:5]=3
        f[:5]=1
        for extra in REPEATS.values():
            m=tally(task,n,f,extra)
            assert np.array_equal(np.bincount(task,m),np.bincount(task)*(1+extra))
            assert (m[(f==0)|(n==f)]==1).all()
            for r in (rng.random(size),np.ones(size),np.arange(size)/size):
                p,q=probability(task,r,m)
                expanded=np.repeat(np.arange(size),m)
                u,v=[x.numpy() for x in score_table(torch.from_numpy(task[expanded]),
                                                   torch.from_numpy(r[expanded]))]
                for a,b in [(p,u),(q,v)]:
                    np.testing.assert_allclose(np.bincount(expanded,b),a,rtol=2.e-14,atol=0)
                np.testing.assert_allclose((p/q)[expanded],u/v,rtol=2.e-14)
                np.testing.assert_array_equal((p/q)[expanded].astype('f'),(u/v).astype('f'))
    t=np.arange(15)%5
    n=np.full(15,2)
    f=np.ones(15,np.int64)
    f[10:]=0
    assert tally(t,n,f,1).tolist()==[3]*5+[2]*5+[1]*5
    for bad in (lambda:tally(t,n,f*4,1),lambda:tally(t,n,f,3),
                lambda:tally(t,n,0*f,1),lambda:probability(t,f*.25,0*f),
                lambda:probability(t,0.*f,f+1),lambda:probability(t,f*2.,f+1)):
        try:
            bad()
        except AssertionError:
            pass
        else:
            raise AssertionError('invalid corpus')
    print('OK expanded catalog weights, ties and invalid inputs')


if __name__=='__main__':
    tests()
