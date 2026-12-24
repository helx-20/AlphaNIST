import numpy as np
from open_segments import operator,combine,views,stats


def main():
    rng=np.random.default_rng(76332)
    t=np.arange(8)
    x=rng.normal(size=(60,8))
    slopes=np.linalg.lstsq(np.array([np.ones(8),t]).T,x.T,rcond=None)[0][1]
    np.testing.assert_allclose(operator(x)[:,1],slopes,atol=1e-14)
    shifted=np.tile([2.,-1.,3.,-4.],4)
    z=10.+np.arange(16)*.26+shifted
    f=combine(z.reshape(2,8))
    np.testing.assert_allclose(f,[2.08,0,0,.26],atol=1e-13)
    f=combine(np.array([[0.]*8,[1.]*8]))
    np.testing.assert_allclose(f,[1.,0.,0.,.25],atol=1e-13)
    end={'plain':92,'official':84}
    a={m:rng.uniform(94,99,(5,e-68)) for m,e in end.items()}
    b={m:r[:,None]+rng.normal(size=(5,5000,r.shape[1])) for m,r in a.items()}
    v=views(b,end)
    for (m,e,k),y in v.items():
        if m=='gap':
            np.testing.assert_allclose(y,v['plain',e,k]-v['official',e,k],atol=1e-12)
    assert stats(a,b,end)['n']==37
    for bad in (83,85):
        try:
            views(a,{'plain':bad,'official':84})
        except AssertionError:
            pass
        else:
            raise AssertionError('partial block accepted')
    print('PASS fitted slope, four-phase offsets, level jump, gap, incomplete block and joint family')


if __name__=='__main__':
    main()
