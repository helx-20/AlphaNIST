"""Cross-check by exact recursion over natural histories, including unequal path lengths."""
from math import isclose
from random import Random
from split_tree_bound import needed_multiplier,extra_floor,ratio_floor,threshold,chord


def eq(a,b):
    assert isclose(a,b,rel_tol=1.e-10,abs_tol=1.e-10),(a,b)


def build(rng,depth,first,only_binary):
    if not depth or depth<4 and rng.random()<.14:
        return dict(value=rng.uniform(-4,4))
    k=1 if rng.random()<.46 else (2 if only_binary and first else rng.choice((2,3,4)))
    p=rng.uniform(.05,.95)
    return dict(k=k,c=rng.uniform(.25,2),next=[(prob,build(rng,depth-1,first and k==1,only_binary))
                                                for prob in (p,1-p)])


def exact(a):
    # Between-child randomness includes dependence of the conditional mean on the next state.
    if 'value' in a:
        a.update(mean=a['value'],v=0.,price=0.,total=0.,spread=0.)
        return
    k=a['k']
    for _,b in a['next']:
        exact(b)
    E=lambda key:sum(p*t[key] for p,t in a['next'])
    mu=E('mean')
    h=sum(p*(t['mean']-mu)**2 for p,t in a['next'])
    a.update(mean=mu,power=h,v=h+E('v'),price=a['c']+E('price'),
             total=k*(a['c']+E('total')),spread=(h+E('spread'))/k)


def check(a,binary):
    exact(a)
    v,c=a['v'],a['price']
    costs=[]
    signals=[]
    jumps=[]
    def walk(t,p,j):
        if 'value' in t:
            return
        m=j*t['k']
        costs.append((p*t['c']/c,m))
        signals.append((p*t['power']/v,m))
        if m>j:
            jumps.append((j,m,p*t['v']/v,p*t['price']/c))
        for prob,s in t['next']:
            walk(s,p*prob,m)
    walk(a,1.,1)
    eq(sum(p for p,m in signals),1.)
    eq(sum(p for p,m in costs),1.)
    d=max(0.,a['total']/c-1)
    g=a['spread']/v
    eq(sum(p*m for p,m in costs),1+d)
    eq(sum(p/m for p,m in signals),g)
    eq(sum(p*m for p,m in signals),1+sum((m-j)*h for j,m,h,w in jumps))
    eq(d,sum((m-j)*w for j,m,h,w in jumps))
    eq(1-g,sum((1/j-1/m)*h for j,m,h,w in jumps))
    r=min(1.,sum(h for j,m,h,w in jumps if j==1))
    first=min(1.,d,sum(w for j,m,h,w in jumps if j==1))
    L=max((h/w for j,m,h,w in jumps),default=0.)
    lim=max(m for p,m in costs)
    ratio=(1+d)*g
    assert ratio>=ratio_floor(d,r,L,lim)-1e-11
    assert ratio>=ratio_floor(d,1.,L)-1e-11
    assert ratio>=1-(1-1/lim)*max(0.,1-1/L if L else 0.)-1e-11
    later=max((h/w for j,m,h,w in jumps if j>1 or m>2),default=0.)
    assert ratio>=extra_floor(d,first,r,later,binary)-1e-11
    if r and ratio<(1+first)*(1-r/2)-1e-11:
        assert later>threshold(first,r,4 if binary else 3)


def equality():
    for k in (2,3,5,8):
        for L in (1,2,10):
            d=(k-1)/L
            eq(ratio_floor(d,1.,L,k),(1+d)/k)
    eq(chord(3),1/3)
    eq(chord(3,True),3/8)
    eq(ratio_floor(.4,0,10),1.4)
    for c,r in ((.2,.36),(.1,.35),(.05361256,.15493583)):
        for k in (3,4):
            L=threshold(c,r,k)
            assert L>r/c
            for factor in (.99,1.,1.01):
                z=L*factor
                # Variance 1-r before first site, then all remaining variance r at the last draw.
                d=c+(k-2)*r/z
                R=(1+d)*(1-r+r/k)
                eq(extra_floor(d,c,r,z,k==4),R)
                prior=(1+c)*(1-r/2)
                if factor==1:
                    eq(R,prior)
                else:
                    assert (R<prior)==(factor>1)


def coverage():
    assert needed_multiplier(.5,.5)==(float('inf'),None)
    assert needed_multiplier(.3,.6,True)==(float('inf'),None)
    assert needed_multiplier(1.,.5)==(2.,None)
    eq(needed_multiplier(.75,.5)[0],11.25)
    eq(needed_multiplier(.75,.5,True)[0],11.55)
    for i in range(2,101):
        q=i/101
        for j in range(1,i):
            s=j/101
            for binary in (True,False):
                L,k=needed_multiplier(q,s,binary)
                if binary:
                    assert not (k&(k-1))
                # At equality this explicit construction hits the target.
                assert L>=q and k>=2
                d=(k-1)*q/L
                eq((1+d)*(1-q+q/k),1-s)
                eq(ratio_floor(d,q,L),1-s)
                # Independent one-dimensional exhaustive check up to beyond the minimizer.
                ks=(2**h for h in range(1,16)) if binary else range(2,1025)
                assert k<=1024
                best=min((1+(h-1)*q/L)*(1-q+q/h) for h in ks)
                eq(best,1-s)


if __name__=='__main__':
    coverage()
    equality()
    rng=Random(102119)
    for binary in (True,False):
        for _ in range(1200):
            check(build(rng,4,True,binary),binary)
    print('2400 exact finite trees, boundary cases, cost, covariance and sharpness checked')
