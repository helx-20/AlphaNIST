from fanout_bound import *
from itertools import product


def main():
    p=memberships(np.array([1,1,2,2]),np.array([2,1,2,1]))
    np.testing.assert_allclose(p.mean(0),np.diff(CUTS))
    np.testing.assert_allclose(p[0],p[2])
    np.testing.assert_allclose(p[1],p[3])
    rng=np.random.default_rng(762)
    n=np.asarray(list(product([1.,1.25,2.,3.,4.,5.],repeat=5)))
    for _ in range(128):
        d=rng.lognormal(size=5)
        v=rng.lognormal(size=5)
        c=d.sum()+rng.uniform(.05,3.)
        a=v.sum()+rng.uniform(.05,3.)
        mass=np.full(5,.16)
        opt=relaxation(c,a,d,v,mass)
        assert opt['feasible']
        g=opt['best']['net']
        assert g>=evaluate(c,a,d,v,n)[2].max()-1.e-12
        ns=np.asarray(opt['lanes'])
        np.testing.assert_allclose(np.maximum(1.,np.sqrt(v/(d*opt['threshold']))),ns)
        other=v/d/ns**2
        np.testing.assert_allclose(other[ns>1.],opt['threshold'])
        assert (other[ns==1.]<=opt['threshold']).all()
        x=np.r_[c,a,np.c_[mass,d,v].ravel()]
        assert integer(x,2)['net']<=integer(x,4)['net']+1.e-14<=g+1.e-11
        assert not relaxation(c,v.sum(),d,v,mass)['feasible']
        assert not relaxation(d.sum(),a,d,v,mass)['feasible']
    d=np.ones(5)
    u=np.array([2.,2.,0.,0.,0.])
    equal=relaxation(6.,12.,d,u,mass)
    assert equal['feasible'] and equal['best']['net']==0.
    x=np.r_[6.,12.,np.c_[mass,d,u].ravel()]
    z=analyze({32:[np.tile(x,(8,1))]},100)
    import json
    json.dumps(z,allow_nan=False)
    assert z['critical'] is None
    # Training assignments cannot depend on the held-out scores.
    b=np.tile(x,(8,1))
    b[4:,4]=16.
    b[4:,5]*=.1
    s=analyze({32:[b]},100)
    assert s['ages']['32']['four']['lanes']==[1]*5
    b[:4,4]=22.
    assert integer(b[0],4) is None
    assert integer(b[0],2) is None
    print('FANOUT_OK')


if __name__=='__main__':
    main()
