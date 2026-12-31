"""Compare the closed form for the transmitted Gaussian mean with direct, split quadrature."""
import math
import numpy as np
import torch
from motion_path import shifts,expected,limits,stream,law


def test():
    for name in ('R','A','W','P','W2','R2'):
        cfg=law(name)
        base=84000
        first=cfg['first']
        n=cfg['length']*1000
        ticks=cfg['steps']
        rows=[f'POOL_PARENT {s} ref 84000 1680020 16515203072 0.001' for s in (first,first+1)]
        for j in range(1,n+1):
            rows.extend(f'POOL_UPDATE {s} {j} 0.006 0.0009765625' for s in (first,first+1))
            if j%200==0:rows.append(f'VERIFIED /dir/model_{base+j}.pt {j*ticks} {j*ticks+350}')
        raw=('\n'.join(rows)+'\n').encode()
        ref=dict(model='ref',lr=.001)
        def go(t):return stream(t,first,base,n,ticks,ref)
        ix,r=go(raw)
        assert len(ix)==n//200 and len(r)==n
        for x,y in [(b'ref',b'wrong'),(b'VERIFIED',b'NO'),(b'0.006',b'0.005'),(b'POOL_UPDATE',b'NO'),
                    (b'0.0009765625',b'0.001953125'),(b'16515203072',b'16515203071')]:
            try:go(raw.replace(x,y,1))
            except (ValueError,AssertionError,KeyError):continue
            raise AssertionError('unchecked receipt')
    torch.manual_seed(118765)
    v=limits('cpu',.9).double()
    p,w=np.polynomial.legendre.leggauss(64)
    count=0
    for scale in (.002,.02,.2,1,3,10):
        sd=scale*torch.exp(.5*torch.randn(8,dtype=torch.double))
        mu=torch.randn(22,8,dtype=torch.double)*14
        for j,k in enumerate((0,-.1,.1,1.,-1.,5.,-5.)):
            mu[2*j,:7]=v+k*sd[:7]
            mu[2*j+1,:7]=-v+k*sd[:7]
        y=expected(mu,sd,v)
        assert torch.equal(y[:,7],mu[:,7])
        for j in range(len(mu)):
            for k in range(7):
                a,b,h=float(mu[j,k]),float(sd[k]),float(v[k])
                cut=sorted(set((-12.,12.,max(-12.,min(12.,(-h-a)/b)),max(-12.,min(12.,(h-a)/b)))))
                d=0.
                for l,r in zip(cut,cut[1:]):
                    z=.5*(r+l+(r-l)*p)
                    d+=.5*(r-l)*np.dot(w,np.clip(a+b*z,-h,h)*np.exp(-.5*z*z))/math.sqrt(2*math.pi)
                assert abs(d-y[j,k].item())<1e-10
                count+=1
        chosen=torch.ones(len(mu),dtype=torch.bool)
        m=shifts((mu,sd),(mu,2*sd),chosen,v)
        assert not any(m['network']) and not m['total'][7]
        v2=shifts((mu,sd),(mu+.3,sd),chosen,v)
        assert not any(v2['scales']) and v2['total']==v2['network']
    print(count,'integrals, 36 damaged logs and both component swaps verified')


if __name__=='__main__':
    test()
