"""Independent closed forms for the two objectives and the same holdout identities."""
import numpy as np
from test_control_stats import fixture
from fork_affine import TESTS,AXES,REPS,SEED,LIMIT,conditioning,analyze,fit


def independent(x):
    z=x.sum(0)
    v=z[8:26].reshape(2,3,3)/z[0]
    h=v-z[27:45].reshape(2,3,3)/z[7]
    return z[1]/z[0],z[26]/z[7],v,h


def direct(x):
    _,_,v,h=independent(x)
    def optimum(m):
        x,y=m[0,1:]
        a,b=m[1,1:]
        c=m[-1,-1]
        return np.array([c*x-b*y,a*y-b*x])/(a*c-b*b)
    return dict(P=optimum(v[0]),Q=optimum(h[0]),B=np.array([0.,1.]),N=np.zeros(2))


def score(x,coef):
    c,d,v,h=independent(x)
    calc={}
    for n,(a,s) in coef.items():
        t=np.array([1.,-a,-s])
        for k,(m,z) in enumerate([(v,c),(h,c+d)]):
            calc[n+str(k)]=np.array([z*(t@q@t) for q in m])
    result=[calc[k[:2]]-calc[k[3:]] for k in TESTS[:-1]]
    result.append(result[0]-result[4])
    return np.stack(result)/calc['N0']


def run():
    _,x,_=fixture()
    s=analyze(x)
    assert s['scores']['family']==18 and s['scores']['defined']==18
    old=direct(x[:96])
    for name,b in old.items():
        np.testing.assert_allclose(b,s['fit']['coef'][name],atol=1.e-12)
    for a in s['fit']['proof'].values():
        assert min(a.values())>=0.
        np.testing.assert_allclose(a['distance'],a['residual'],atol=1.e-12)
    z=x.copy()
    z[96:]=z[96:][::-1]
    z[96,26]*=1.5
    assert analyze(z)['fit']==s['fit']
    j=s['scores']
    checked=score(x[96:],old)
    rng=np.random.default_rng(SEED)
    samples=rng.multinomial(96,np.ones(96)/96,size=REPS)
    draws=np.array([score(w[None,:],old) for w in samples@x[96:]])
    sd=draws.std(0,ddof=1)
    c=np.quantile(np.abs((draws-checked)/sd).max((1,2)),.95)
    assert np.isclose(c,j['critical'],rtol=1.e-8)
    for i,k in enumerate(TESTS):
        for l,a in enumerate(AXES):
            v=j['values'][k][a]
            t=checked[i,l]
            u=sd[i,l]
            np.testing.assert_allclose([v['value'],v['se'],*v['joint']],[t,u,t-c*u,t+c*u],atol=1.e-12)
    # Test the actual policy for nearly collinear features on either target.
    eye=np.eye(3)
    for r in [1.,1.-1.e-11,1.2]:
        m=eye.copy()
        m[1,2]=m[2,1]=r
        assert conditioning(m)['ratio']<=LIMIT
    for k in [1.e-15,1.e5]:
        m=eye.copy()
        m[2,2]=k
        assert abs(conditioning(m)['ratio']-1.)<1.e-14
    u=x[:96].copy()
    u[:,27:45]*=1000.
    assert fit(u)['coef'] is None
    u=x.copy()
    u[:96,8:26].reshape(96,2,3,3)[:,0,1,1]=0
    assert analyze(u)['scores'] is None
    print('96+96 split, closed-form coefficients, both identities, 18 shared intervals and singular guards OK')


if __name__=='__main__':
    run()
