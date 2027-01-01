"""Small full-vector checks for the two-per-pool identities, plus corruption tests."""
import numpy as np
from pathlib import Path
from clean_change_stats import components,derive,summary,read,check,inputs


def direct(x):
    m=x.mean(1)
    w=np.mean(np.sum((x[:,0]-x[:,1])**2,axis=1))/2
    between=m.var(0,ddof=1).sum()-w/2
    v=w+between
    d=(x*x).sum(2).mean()
    return v,w,between,d,d-v


def test():
    rng=np.random.default_rng(12039)
    for n,k in [(2,4),(11,3),(24,58)]:
        x=rng.normal(size=(8,n,2,k))
        x[...,0]+=1.3
        lr=rng.uniform(1.e-5,7.e-5,(8,n,2))
        a=x.reshape(8,2*n,k)
        g=a@a.transpose(0,2,1)
        q=derive(g,lr.reshape(8,-1))
        r=np.linalg.norm(x,axis=3,keepdims=True)
        for name,vec in [('raw',x),('per_lr',x/lr[...,None]),('radial',r),('angular',x/r)]:
            for i in range(8):np.testing.assert_allclose(q[name][i],direct(vec[i]),rtol=1e-11,atol=1e-11)
        stable=derive(g*9,lr.reshape(8,-1)*3)
        np.testing.assert_allclose(stable['angular'],q['angular'],atol=1e-12)
        np.testing.assert_allclose(stable['per_lr'],q['per_lr'],rtol=1e-10)
    home=Path(__file__).resolve().parent
    data=read(home)
    for p in ['base','both']:
        src=inputs(home,p)
        for j in (0,64):
            g,_=data[p+str(j)]
            for mode in ('asym','negative','rescale','nan'):
                h=g.copy()
                if mode=='asym':h[3,1,2]+=0.001
                if mode=='negative':h[0,0,0]=-2.
                if mode=='rescale':h[2]*=1.01
                if mode=='nan':h[5,5,3]=np.nan
                try:check(h,src['windows'][str(j)])
                except AssertionError:pass
                else:raise AssertionError(mode)
    d=summary(data)
    assert 1<d['critical']<5 and sum(len(v) for v in d['results'].values())==20
    print('3 direct vector tests, 16 corruptions, critical',d['critical'])
    for a,v in d['results'].items():
        print(a,[(k,*(round(z,4) for z in (x['ratio'],*x['interval']))) for k,x in v.items()])


if __name__=='__main__':
    test()
