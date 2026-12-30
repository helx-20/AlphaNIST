"""Small exact cross-checks of all 114/38 intervals and both signed interactions."""
from itertools import combinations
import numpy as np
import nine_stats as s


def direct(x,scaled):
    m=s.METHODS
    values={'endpoint':x[:,0]} if scaled else {'first':x[:,:4].mean(1),'last':x[:,4:].mean(1)}
    if not scaled:
        values['change']=values['last']-values['first']
    out={}
    for w,z in values.items():
        for a,b in combinations(m,2):
            out[b+'_'+a+'_'+w]=z[:,m.index(b)]-z[:,m.index(a)]
        out['dose_interaction_'+w]=z[:,6]-z[:,5]-z[:,2]+z[:,1]
        out['contact_interaction_'+w]=z[:,4]-z[:,3]-z[:,2]+z[:,1]
    return out


def test(scaled):
    shape=(5,5,10)
    n=(1 if scaled else 8)
    ix=np.tile([0,1,1,1,2,2,4,6,7,7],(5,5,1))
    y=np.random.default_rng(643).integers(0,6,size=(*shape,n,9))
    d=s.analyze(y,ix,scaled,reps=100)
    assert (d['slots'],d['trials'],d['family'])==(150,250,38 if scaled else 114)
    assert np.asarray(d['counts']).sum()==250*n*9
    seed=979902 if scaled else 979901
    assert d['seed']==seed
    rng=np.random.default_rng(seed)
    draws=np.zeros((100,n,9))
    for i in range(5):
        for j in range(5):
            key=ix[i,j]
            bag=np.unique(key)
            for k,row in enumerate(rng.choice(bag,(100,len(bag)))):
                who=np.concatenate([np.flatnonzero(key==p) for p in row])
                draws[k]+=(y[i,j,who]==0).mean(0)*4.
    points=direct((y==0).mean((0,1,2))[None]*100,scaled)
    samples=direct(draws,scaled)
    assert set(points)==set(d['items'])==set(samples)
    deviations=[]
    for k,v in d['items'].items():
        mu=points[k][0]
        u=samples[k]
        se=u.std(ddof=1)
        np.testing.assert_allclose([mu,se],[v['pp'],v['se']],atol=1.e-11)
        deviations.append(abs(u-mu)/se)
    critical=np.quantile(np.max(deviations,axis=0),.95)
    np.testing.assert_allclose(critical,d['critical'],atol=1.e-11)
    for k,v in d['items'].items():
        h=critical*samples[k].std(ddof=1)
        np.testing.assert_allclose(v['joint'],points[k]+np.array([-h,h]),atol=1.e-11)
    for w,gap in d['gaps'].items():
        a=d['means'][w]
        for m,info in gap.items():
            lo,hi=info['joint']
            np.testing.assert_allclose(max(a.values())-a[m],info['pp'])
            assert lo<=info['pp']<=hi and bool(info['excluded_by'])==(lo>0)
    y[...,8]=y[...,7]
    e=s.analyze(y,ix,scaled,reps=100)
    assert all(gap is None for gap in e['gaps'].values())
    assert all(e['items']['A_F_'+w]['direction']=='undefined' for w in e['means'])


if __name__=='__main__':
    for scale in (False,True):
        test(scale)
    print('Nine-method paired resampling, timing windows, interactions and ties OK')
