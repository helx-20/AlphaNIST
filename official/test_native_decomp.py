"""Independent quadrature of clipped actions plus a closed-form three-factor attribution test."""
import numpy as np
from scipy.integrate import quad
from native_decomp import attribution,table


def cost(x,p,y,q,h):
    edges=sorted([(-h-x)/p,(h-x)/p,(-h-y)/q,(h-y)/q])
    def apply(a):return min(h,max(-h,a))
    def f(z):
        return (apply(x+p*z)-apply(y+q*z))**2*np.exp(-z*z/2)/np.sqrt(2*np.pi)
    return quad(f,-14,14,points=[i for i in edges if -14<i<14],epsabs=1.e-12)[0]


def closed(z):
    out=[]
    for i,j,k in [(1,2,4),(2,1,4),(4,1,2)]:
        out.append((z[i]-z[0])/3+(z[i+j]-z[j]+z[i+k]-z[k])/6+(z[7]-z[j+k])/3)
    return np.array(out)


def run():
    r=np.random.default_rng(140273)
    for i in range(10):
        z=r.random((8,12,8))
        z[0]=0
        assert np.max(abs(attribution(z)-closed(z)))<1.e-12
    size=4
    c=r.standard_normal((4,size,8))*3
    s=np.exp(r.standard_normal((2,8)))
    b=np.linspace(.6,4,7)
    rows=np.arange(size)
    for factor in (.5,1.):
        u=table(c,s,b,factor,dict(all=rows<4,even=rows%2==0))
        by=np.zeros((8,size,8))
        for m in range(8):
            for j in range(size):
                for k in range(8):
                    x,y=c[0,j,k],c[m%4,j,k]
                    p,q=factor*s[0,k],factor*s[m//4,k]
                    by[m,j,k]=(x-y)**2+(p-q)**2 if k==7 else cost(x,p,y,q,b[k])
        for key,use in [('all',rows),('even',rows[::2])]:
            a=by[:,use].mean(1)
            assert np.max(abs(a-u[key]['applied']))<2.e-10
            assert np.max(abs(closed(a)-u[key]['parts']))<2.e-10
    print('10 tensor tests, 448 independent quadratures, 64 unclamped eighth-axis values verified')


if __name__=='__main__':run()
