"""Check both KKT endpoints, an interior optimum, conditioning, units, and holdout isolation."""
import numpy as np
from future_balance import objective,fit,values,analyze,TESTS,AXES,COUNT


def parabola(b,h=np.eye(2)):
    b=np.asarray(b,dtype=float)
    a=np.eye(3)
    a[1:,1:]=h
    a[1:,0]=a[0,1:]=h@b
    a[0,0]=1.+b@h@b
    return a


def curve():
    u=parabola([0.,1.])
    v=parabola([1.,0.])
    mix=objective(np.stack((u,v)))
    np.testing.assert_allclose(mix['coef'],[.5,.5])
    np.testing.assert_allclose(mix['change'],[-.5,-.5])
    assert abs(mix['alpha']-.5)<1.e-12
    for i in (0,1):
        m=np.stack([u,u])
        m[i]*=2.
        p=objective(m)
        assert p['alpha']==i
        np.testing.assert_allclose(p['coef'],[0.,1.])
    for r in [1.,1.+1.e-12,-1.,1.-1.e-12]:
        a=np.array([[1.,r],[r,1.]])
        assert objective(np.stack((u,parabola([0.,0.],a))))['coef'] is None
    rng=np.random.default_rng(416)
    for _ in range(40):
        z=[]
        for n in (0,1):
            k=rng.normal(size=(4,2))
            z.append(parabola(rng.normal(size=2),k.T@k+.3*np.eye(2)))
        z=np.stack(z)
        f=objective(z)
        b=np.asarray(f['coef'])
        a=np.array([1.,-1.,-1.])
        v=np.r_[1.,-b]
        # Direct substitution verifies the change, without the polarization identity.
        np.testing.assert_allclose(f['change'],[v@m@v-a@m@a for m in z],atol=1.e-11)
        assert abs(f['upper']-f['lower'])<=1.e-10
        assert f['upper']<=1.e-10
        alt=objective(z[::-1])
        np.testing.assert_allclose(alt['coef'],b,rtol=1.e-11,atol=1.e-11)
        other=np.c_[np.ones(500),rng.normal(size=(500,2))]
        test=np.stack([np.einsum('ij,jk,ik->i',other,m,other)-a@m@a for m in z])
        assert test.max(0).min()>=f['upper']-1.e-10
    print('certificate verified at endpoints and intersections')


def inputs():
    rng=np.random.default_rng(986)
    x=np.zeros((192,COUNT))
    for y in x:
        n,m=rng.integers(100,900),rng.integers(2100,4400)
        c,d=rng.uniform(40,68),rng.uniform(1.,3.)
        v=np.stack([parabola(rng.normal(size=2),np.array([[1.,.41],[.41,1.2]])),
                    3.*parabola(rng.normal(size=2))])
        g=v*rng.uniform(.02,.11)+np.eye(3)[None,:,:]*.001
        y[0],y[1],y[7],y[26]=n,c*n,m,d*m
        y[2:4]=n*v[:,0,0]
        y[4:7]=np.r_[rng.uniform(.7,1.4)*c,v[:,0,0]*rng.uniform(.8,1.6)]*n
        y[8:26]=n*v.ravel()
        y[27:45]=m*g.ravel()
    return x


def check():
    x=inputs()
    info=analyze(x)
    stat=info['scores']
    b=info['fit']['coef']
    assert stat['family']==stat['defined']==20 and len(TESTS)==10
    changes,allj=values(x[96:].sum(0,keepdims=True),b)
    row=x[96:].sum(0)
    np.testing.assert_allclose(allj['U'][0],row[4]/row[0]*row[5:7]/row[0])
    for i in (0,1):
        coef=np.r_[1.,-np.asarray(b)]
        price=row[1]/row[0]+i*row[26]/row[7]
        for axis in range(2):
            m=row[8:26].reshape(2,3,3)[axis]/row[0]-i*row[27:45].reshape(2,3,3)[axis]/row[7]
            np.testing.assert_allclose(allj['M'+str(i)][0,axis],price*(coef@m@coef))
    for i,k in enumerate(TESTS):
        for j,name in enumerate(AXES):
            got=stat['values'][k][name]
            np.testing.assert_allclose(changes[0,i,j],got['value'])
            assert got['joint'][0]<got['value']<got['joint'][1]
    z=x.copy()
    z[96:,26]*=2.
    b2=analyze(z)
    assert b2['fit']==info['fit'] and stat['inputs']!=b2['scores']['inputs']
    y=x.copy()
    for p in [8,27]:
        y[:,p:p+18].reshape(-1,2,3,3)[:,1]*=56.
    y[:,3]*=56.
    y[:,6]*=56.
    np.testing.assert_allclose(fit(y[:96])['coef'],b,atol=1.e-12)
    np.testing.assert_allclose(changes,values(y[96:].sum(0,keepdims=True),b)[0],atol=1.e-12)
    y[:96,8:26].reshape(-1,2,3,3)[:,:,2,2]=-5.
    assert analyze(y)['scores'] is None
    print('matched prices, two scales and held-out batch isolation passed')


if __name__=='__main__':
    curve()
    check()
