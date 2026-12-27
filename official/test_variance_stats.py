import numpy as np
from variance_stats import inference,resample,normalize,ratios,PAIRS,KEYS,compare,SEED
from stream_evidence import METRICS


def main():
    rng=np.random.default_rng(54732)
    x=rng.uniform(.3,1.,size=(3,96,14))
    x[:,:,:2]*=[45,2900]
    x[:,:,2:5]*=[540,500,210]
    x[:,:,5:]*=[400,72,98,600,40,30,150,230,220]
    n=257
    stats=inference(x,n)
    assert stats['family']==12
    tot=resample(x,SEED,n)
    weights=np.random.default_rng(SEED).multinomial(96,np.ones(96)/96,size=(n,3))
    for i in [0,2,249,250,256]:
        np.testing.assert_allclose(tot[i+1],(x*weights[i,:,:,None]).sum((0,1)))
    c,g,r,b=ratios(normalize(tot))
    effect=np.empty((n+1,2,6))
    for a,v in enumerate(tot):
        for j in (0,1):
            cost=v[1]/v[0]
            var=v[2+j]/v[0]
            raw=[0.,0.,0.,0.]
            for h in range(3):
                dt=v[5+h*3]/v[4]
                gain=v[6+h*3+j]/v[4]
                raw[h]=(cost+dt)*(var-gain)/(cost*var)-1.
                np.testing.assert_allclose(b[a,j,h],(1.+dt/cost)*(1.-2*gain/var)-1.)
            effect[a,j]=[raw[h]-raw[k] for h,k in PAIRS]
    np.testing.assert_allclose(compare(tot),effect,atol=1.e-14)
    sd=effect[1:].std(0,ddof=1)
    cut=np.percentile((np.abs(effect[1:]-effect[0])/sd).reshape(n,12).max(1),95)
    np.testing.assert_allclose(cut,stats['critical'])
    for j,m in enumerate(METRICS):
        for k,name in enumerate(KEYS):
            e=stats['scales'][m][name]
            np.testing.assert_allclose(e['upper'],effect[0,j,k]+cut*sd[j,k])
    for bad in (0,1,2,3,4):
        q=x.copy()
        q[:,:,bad]=0
        try:
            inference(q,12)
        except AssertionError:
            continue
        raise AssertionError('invalid denominator')
    print('VARIANCE_STATS_OK')


if __name__=='__main__':
    main()
