"""Exact finite checks for a costed split and descent inequalities."""
from fractions import Fraction as F
from math import comb,log,cosh
from itertools import product
import numpy as np
from split_bound import best,saved,window


def scalar():
    # Same prefix copied after 80 actions. Integrate its type before composing the batch.
    v=F(1,16)
    single=[F(1,2),F(1,2)]
    pair=[sum(F(comb(2,i))*p**i*(1-p)**(2-i)/2 for p in (F(1,10),F(9,10)))
          for i in range(3)]
    assert pair==[F(41,100),F(18,100),F(41,100)]
    def law(one,n):
        mass=[F(1)]
        for _ in range(n):
            row=[F(0)]*(len(mass)+len(one)-1)
            for (i,x),(j,y) in product(enumerate(mass),enumerate(one)):
                row[i+j]+=x*y
            mass=row
        assert sum(mass)==1
        return [(F(i,2*n*(len(one)-1)),p) for i,p in enumerate(mass)]
    original=law(single,12)
    split=law(pair,10)
    def mean(x,func):
        return sum(func(g)*p for g,p in x)
    var=lambda x:mean(x,lambda u:(u-F(1,4))**2)
    assert var(original)==v/12 and var(split)==F(41,8000)
    assert 1-var(split)/var(original)==F(2,125)
    assert (var(original)-var(split))/2==F(1,24000)
    A,C=F(9,800)/10,v*(F(1,10)-F(1,12))
    assert A/C==F(27,25) and var(original)-var(split)==A-C
    for alpha,beta in [(-2,3),(1,4),(2,2),(-1,-1),(1,1.04)]:
        for z,eta in product((-.65,.5,3.),(.2,1.,1.3)):
            f=lambda g:alpha*(z-eta*g)**2/2+(beta-alpha)*log(cosh(z-eta*g))
            d=mean(original,f)-mean(split,f)
            assert eta**2/2*(alpha*A-beta*C)-1e-13<=d<=eta**2/2*(beta*A-alpha*C)+1e-13


def selective():
    # Full vectors include the prefix; select one prefix only. Independent and coupled.
    p=np.array([.2,.3,.5])
    x=np.array([[[1,-2],[3,4]],[[.2,.5],[-1,2]],[[2.,2.],[2.,1.]]])
    h=np.array([[2.,1.],[1.,3.]])
    for rho in (-1.,-.4,0.,.8,1.):
        g,xs,w=[],[],[]
        for i,a,b in product(range(3),range(2),range(2)):
            # Joint law of two symmetric Bernoulli draws with given correlation.
            w.append(p[i]*(1+rho*(1 if a==b else -1))/4)
            g.append(x[i,a])
            xs.append((x[i,a]+x[i,b])/2 if i==0 else x[i,a])
        w=np.array(w)
        g,xs=np.array(g),np.array(xs)
        np.testing.assert_allclose(w@g,w@xs)
        cov=lambda u:u.T@(w[:,None]*u)-np.outer(w@u,w@u)
        d=cov(g)-cov(xs)
        diff=x[0,0]-x[0,1]
        np.testing.assert_allclose(d,p[0]*(1-rho)*np.outer(diff,diff)/8,atol=1e-14)
        q=lambda u:np.einsum('ij,jk,ik->i',u,h,u)
        np.testing.assert_allclose(w@(q(1-g)-q(1-xs)),np.trace(h@d),atol=1e-13)


def quadratic():
    before=np.eye(2)/12
    after=np.diag([1.,.5])/10
    assert abs(1-np.trace(after)/np.trace(before)-.1)<1e-14
    assert abs(np.trace(np.diag([3.,1.])@(before-after))/2+1/120)<1.e-14
    for h,eta in ((2.,.2),(1.,1.),(3.,.6)):
        for n in (1,2,5):
            def expected(v):
                y=np.full(1,1.7)
                for _ in range(n):
                    center=(1-h*eta)*y
                    y=np.concatenate((center-eta*np.sqrt(v),center+eta*np.sqrt(v)))
                return h*np.mean(y*y)/2
            a=1/192
            b=41/8000
            pred=h*eta**2*(a-b)/2*sum((1-h*eta)**(2*i) for i in range(n))
            assert abs(expected(a)-expected(b)-pred)<1.e-14


def sharp():
    for k,c,r in product((2,3,5,9),(0.,.1,.5,1.),(0.,.25,.36,.7,1.)):
        t=np.diag([r,0.])
        u=np.diag([0.,1-r])
        raw=t+u
        diff=raw-(1+(k-1)*c)*(u+t/k)
        a=(k-1)*(1-c)*r/k
        b=(k-1)*c*(1-r)
        for low,high in ((-.5,2.),(1.,3.),(1.,1.)):
            np.testing.assert_allclose(np.trace(np.diag([low,high])@diff),low*a-high*b,atol=2.e-15)
            np.testing.assert_allclose(np.trace(np.diag([high,low])@diff),high*a-low*b,atol=2.e-15)
        assert abs(np.trace(diff)-saved(c,r,k))<1.e-12


def optimize():
    for a,b in product(range(1,100),repeat=2):
        c,r=a/100,b/100
        item=best(c,r)
        assert item['integer']<=100
        vals=[saved(c,r,k) for k in range(1,103)]
        assert abs(item['achieved']-max(vals))<2e-13 and item['upper']>=max(vals)-2e-13
        assert (max(vals)>1e-12)==(b*(100+a)>200*a)
        assert (item['upper']>.5+1e-12)==(a<50 and 2*b>100 and (2*b-100)**2>4*a*(100-a))
        assert all(abs(vals[k]-vals[k-1]+c*(1-r)-r*(1-c)/(k*(k+1)))<1.e-12 for k in range(1,102))
    assert best(1,1)['integer']==1 and best(0,1)['integer'] is None
    assert best(.2,0)['integer']==1 and abs(best(0,.3)['upper']-.3)<1e-15
    assert abs(window(.2,.36)['envelope']['upper']-.032)<1.e-12


if __name__=='__main__':
    scalar()
    selective()
    quadratic()
    sharp()
    optimize()
    print('exact 12 vs 10 exercise, selective coupling, curvature bounds and 9801 cost pairs passed')
