import numpy as np
from global_prior import risk,smooth,bands,BANDS
from pool_forecast import proposal


def run():
    x=np.repeat(np.linspace(0,1,BANDS),16)
    b=bands(x)
    assert np.bincount(b).tolist()==[16]*BANDS
    n=np.full_like(x,5.)
    y=np.arange(len(x))%3
    m=1.+y
    z,check=risk(x,n,y,n*m,y*m)
    expected=(y[:16]*m[:16]).sum()/(n[:16]*m[:16]).sum()
    assert check['mean'][0]==expected
    np.testing.assert_allclose(z[:16],(y[:16]+8*expected)/13,rtol=1.e-12)
    order=np.random.default_rng(7391).permutation(len(x))
    alt,_=risk(x[order],n[order],y[order],(n*m)[order],(y*m)[order])
    np.testing.assert_array_equal(alt,z[order])
    assert (proposal(smooth(z))>=.5/len(z)).all()
    q=proposal(smooth(n*0))
    assert np.all(q==1./len(x))
    no_data,_=risk(x,n*0,y*0,n*0,y*0)
    np.testing.assert_allclose(no_data,x,atol=1.e-14)
    assert len(np.unique(bands(n*.01)))==1
    print('GLOBAL_PRIOR_OK')


if __name__=='__main__':
    run()
