"""Check same-draw/other-draw weights against ordered enumeration."""
import numpy as np
from repeat_trials import paired,profile


def check():
    rng=np.random.default_rng(230998)
    total=0
    for k in range(300):
        n=rng.integers(1,25)
        sid=rng.integers(0,1+k%10,n)
        out=rng.integers(0,6,(n,3))
        out[rng.random(out.shape)<.62]=0
        o,a,b=out.T
        t=rng.integers(1,376,(n,2))
        row=profile(o,out[:,1:],sid,t,sid>=0)
        assert row['exact']==sum(int(i==j==l) for i,j,l in out)
        assert row['both_time']==sum(int(j==l!=0 and u==v) for (_,j,l),(u,v) in zip(out,t))
        r=paired(sid,a,b)
        other=same=cnt=mass=both=0
        for i,s in enumerate(sid):
            js=[j for j,u in enumerate(sid) if i!=j and u==s]
            if not js:
                continue
            cnt+=1
            same+=int(bool(a[i])!=bool(b[i]))
            for j in js:
                for x in (a[i],b[i]):
                    for y in (a[j],b[j]):
                        mass+=bool(x)/(4*len(js))
                        other+=(bool(x)!=bool(y))/(4*len(js))
                        both+=bool(x*y)/(4*len(js))
                        total+=1
        np.testing.assert_allclose([cnt,same,other,mass,both],
                                   [r[q] for q in ['n','same','other','failure','both_other']])
    print('repeat enumerated',total)


if __name__=='__main__':
    check()
