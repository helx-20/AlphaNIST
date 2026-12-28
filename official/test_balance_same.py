"""Compare every independent delete-one estimate to brute force, including non-square panels."""
import numpy as np
import torch
from balance_cross_gram import products
from balance_same import EDGES,NAMES,METRICS,contrasts,intervals


def entries(x):
    means=x.mean(1)
    z=means@means.swapaxes(-2,-1)
    t=means@means.sum(0).swapaxes(-2,-1)-z
    v=np.square(x-means[:,None]).sum(-1).mean(1)
    return (z,t,v),torch.as_tensor(means)


def direct(x,y):
    out={}
    for t,nm in enumerate(NAMES):
        for k,i,j in EDGES:
            a=x[:,:,t,i,:]
            b=y[:,:,t,j,:]
            first,second=a.mean(1),b.mean(1)
            def u(data):
                return np.mean([p@q for h,p in enumerate(data) for z,q in enumerate(data) if h!=z])
            s,h=u(first),u(second)
            c=np.mean([p@q for p in first for q in second])
            v=np.square(a).sum(-1).mean()-s
            w=np.square(b).sum(-1).mean()-h
            scale=c/s
            assert s>0 and c>0
            # Literal moments of the new group multiplied by 1/scale.
            offset=u(second/scale)+s-2*np.mean([p@q for p in first for q in second/scale])
            vratio=(w/(scale**2))/v
            eratio=vratio+offset/v
            d2=(c/v)**2
            result=(s/v,c/v,100*(vratio-1),100*(eratio-1),(vratio-1)*d2,
                    (vratio-.5)*d2,(eratio-1)*d2,(eratio-.5)*d2)
            for m,d in zip(METRICS,result,strict=True):
                out[f'{nm}_{k}_{m}']=d
    return out


def run():
    rng=np.random.default_rng(354121)
    a,b=[rng.normal(loc=m,size=(n,4,2,3,13)) for m,n in ((1.3,7),(.9,10))]
    x,l=entries(a)
    y,r=entries(b)
    cross=products(l,r)
    out=contrasts(x,y,cross)
    brute=[direct(a,b)]
    for i in range(len(a)):
        brute.append(direct(np.delete(a,i,0),b))
    for i in range(len(b)):
        brute.append(direct(a,np.delete(b,i,0)))
    t=intervals(x,y,cross,200)
    assert t['n']==[7,10] and 0<t['critical']<6
    for k,v in out.items():
        expected=np.array([q[k] for q in brute])
        np.testing.assert_allclose(v,expected,rtol=1e-11,atol=1e-11)
        se2=sum(np.square(d-d.mean()).sum()*(len(d)-1)/len(d) for d in (expected[1:8],expected[8:]))
        z=t['items'][k]
        np.testing.assert_allclose([z['point'],z['se']],[expected[0],np.sqrt(se2)],rtol=1e-10)
    for k in ('left','right','total'):
        old=np.array(cross[k])
        old.flat[0]+=.03
        try:
            contrasts(x,y,dict(cross,**{k:old}))
        except AssertionError:
            continue
        raise AssertionError('wrong '+k)
    from balance_same import projected
    assert 'v' not in projected(1.,1.,-1.,.1) and 'mse' not in projected(0.,2.,1.,.3)
    z=projected(.2,.05,.1,.25)
    assert abs(z['v'])<1.e-12 and abs(z['mse'])<1.e-12
    # Same variance after rescaling, but orthogonal mean increases MSE.
    z=projected(.2,.15,.1,.25)
    np.testing.assert_allclose(z['mse'],40.)
    print('48 projected contrasts, 17 independent deletions, exact jackknife SEs and three corruptions passed')


if __name__=='__main__':
    run()
