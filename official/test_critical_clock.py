"""Brute force checks for incomplete labels, tied cutoffs, and excluding the index trial."""
import itertools
import numpy as np
from critical_clock import outcomes,masks
from critical_coverage import interval,top,groupmean
from critical_repeat import compare,bands


def test():
    rng=np.random.default_rng(77130)
    for i in range(300):
        c=rng.integers(0,4,size=9)
        arrived=(c==0)|((c==1)&rng.integers(0,2,size=9).astype(bool))
        x=rng.integers(0,9,size=(9,32))==1
        x[:,-1]=c==1
        p=dict(code=c,arrived=arrived,phases=x,peak=x.any(1)*51.)
        h=masks(p)
        status=outcomes(p,h['t16'])
        raw=np.round(rng.uniform(size=9),1)
        q=top(raw,np.zeros(9),.36)
        assert np.isclose(q.sum(),3.24)
        assert np.allclose(q,groupmean(q,(raw*10).astype(int)))
        assert (np.diff(q[np.argsort(raw)])>=0).all()
        a=status['sure']
        b=status['unknown']
        ratios=[]
        for bits in itertools.product([True,False],repeat=int(b.sum())):
            z=a.copy()
            z[b]=bits
            if z.any():
                ratios.append(q[z].mean())
        bound=interval(q,a,b)
        if ratios:
            np.testing.assert_allclose(bound,[min(ratios),max(ratios)])
        else:
            assert bound==[None,None]
        unit=rng.integers(0,4,9)
        u=bands(raw,unit)
        assert np.all(u//10==unit)
        out=compare(unit,c,h['h1'],unit//2)
        n,tot=0,np.zeros(2)
        for k in range(len(c)):
            if c[k]==0 and h['h1'][k]:
                z=[c[t] for t in range(len(c)) if unit[t]==unit[k] and k!=t]
                if z:
                    n+=1
                    tot+=np.mean([[v==1,v!=0] for v in z],0)
        assert out['peak']['count']==n
        np.testing.assert_allclose(out['peak']['contact_or_any'],tot)
    print('300 cases of partial identification, fractional ties and cross-attempt pairs passed')


if __name__=='__main__':
    test()
