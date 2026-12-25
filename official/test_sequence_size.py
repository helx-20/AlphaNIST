"""Two competing sources. Second decision depends on the full history of both initial lanes."""
from itertools import product
from pathlib import Path
import sys
import numpy as np
from sequence_size import run

def check(look_ahead):
    ys=[]
    zs=[]
    freq=[]
    for bits in product((-1,1),repeat=8):
        x,y,a,b,c,d,u,v=bits
        # First choice: low x loses to high y. Ties go to x.
        first=int(x<y)
        # Second choice observes both new increments a,b. Never reuse the first source.
        second=1-first
        use=(a+b>=0) if not look_ahead else (c,d)[second]>0
        initial=np.array([x,y])
        middle=np.array([a,b])
        end=np.array([c,d])
        z=initial+middle*(2+initial)+end*(3+middle)
        other=z.copy()
        other[first]=initial[first]+u*(2+initial[first])+v*(3+u)
        # Enumerate the independent final innovation of a second copy even if it is not used.
        for w in (-1,1):
            tmp=other.copy()
            if use:
                tmp[second]=z[second]+(w-end[second])*(3+middle[second])
            zs.append(z)
            ys.append(.5*(z+tmp))
            freq.append([i==first or i==second and use for i in range(2)])
    base,avg=np.array(zs),np.array(ys)
    dv=avg-base
    savings=base.sum(1).var()-avg.sum(1).var()
    gain=np.square(dv).sum(1).mean()
    if look_ahead:
        assert abs(avg.sum(1).mean()-base.sum(1).mean())>.1 and abs(savings-gain)>.1
    else:
        assert np.cov(np.array(freq).T)[0,1]<0
        np.testing.assert_allclose(dv.mean(0),0.,atol=1.e-14)
        assert abs(savings-gain)<1.e-13
        assert (dv[:,0]*dv[:,1]).mean()==0.
        for i in (0,1):
            assert (dv[:,i]*base[:,1-i]).mean()==0.


if __name__=='__main__':
    check(False)
    check(True)
    if len(sys.argv)>1:
        z=run(Path(sys.argv[1]))
        from json import loads
        other=loads((Path(sys.argv[1])/'sequenceSize76.json').read_bytes())
        assert z['source']==other['source']
        assert z['openings']*2*384==2605056
        for n,t in z['half'].items():
            for m,s in t.items():
                for k,v in s.items():
                    np.testing.assert_allclose(v,other['half'][n][m][k],rtol=1.e-10)
    print('Adaptive competing selections, cross-products, look-ahead failure and precision planning OK')
