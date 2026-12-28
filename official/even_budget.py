"""Discrete allocation with certified lower cost and no history loss, one task at a time."""
import math
import numpy as np
from scipy.optimize import minimize

Q=10**7
G=10**14


def prices(history,base):
    """Enclose normalized scores exactly. Only integer floors enter the certificates."""
    assert history.dtype.kind=='i' and len(history)==len(base) and history.shape[1]==5
    n=history[:,0]
    f=history[:,1:].sum(1)
    early=history[:,1]
    assert np.all(history>=0) and (n>=2).all() and (n>=f).all() and (n<100000000).all()
    assert base.dtype.kind=='i' and (base>=1).all() and base.sum()==2*len(base)
    den=n*(n-1)
    out=[]
    for z in (early,f-early):
        h=z*(n-f)
        down=np.array([int(a)*G//int(b) for a,b in zip(h,den,strict=True)],np.int64)
        up=np.array([int((int(a)*G+int(b)-1)//int(b)) for a,b in zip(h,den,strict=True)],np.int64)
        s0=sum(int(x)*int(y) for x,y in zip(down,base,strict=True))
        s1=sum(int(x)*int(y) for x,y in zip(up,base,strict=True))
        assert s1>=s0>0
        num=int(base.sum())*Q
        lo=np.array([int(v)*num//s1 for v in down],np.int64)
        hi=np.array([(int(v)*num+s0-1)//s0 for v in up],np.int64)
        assert np.all(lo<=hi) and (hi-lo).max()<=5
        out.append((lo,hi))
    return np.stack(out).transpose(1,2,0)


def pick(limit,cap,cost,price,bonus):
    """Minimum of a separable cost subject to a fixed number of extras. Lexicographic ties."""
    assert cost.ndim==1 and price.shape==cost.shape and cost.dtype==price.dtype
    assert cost.min()>=0 and bonus>=0 and cap>=2 and 0<limit<=len(cost)*(cap-1)
    if cost.dtype.kind=='i':
        assert cost.min()>=0 and price.min()>=0
        assert int(cost.max())*(2*cap+1)+int(price.max())+int(bonus)<2**61
    marginal=cost[:,None]*np.arange(3,2*cap,2,dtype=np.int64)[None,:]-price[:,None]
    marginal[:,0]-=bonus
    flat=marginal.ravel()
    level=np.partition(flat,limit-1)[limit-1]
    keep=flat<level
    take=limit-int(keep.sum())
    keep[np.flatnonzero(flat==level)[:take]]=True
    bins=keep.reshape(marginal.shape)
    m=1+bins.sum(1)
    assert m.sum()==len(m)+limit and m.max()<=cap
    return m


class Budget:
    def __init__(self,h,m):
        self.base=m
        self.n=len(m)
        self.need=int((m>1).sum())
        self.cap=int(m.max())
        lo,hi=prices(h,m)
        self.eligible=(hi.max(1)>0)
        assert (m[~self.eligible]==1).all()
        self.lo,self.hi=lo[self.eligible],hi[self.eligible]
        self.initial=m[self.eligible]
        self.u=(self.lo+self.hi)*(.5/Q)
        self.c=(self.u**2).sum(1)
        self.lower=np.array([(a*a+b*b)//Q for a,b in self.lo.tolist()],np.int64)
        self.upper=np.array([((a*a+b*b)+Q-1)//Q for a,b in self.hi.tolist()],np.int64)
        assert int(self.upper.max())*self.cap**2<2**61
        assert int(self.hi.max())*self.cap*self.n<2**61
        self.base_cost=self.cost(self.initial)
        self.minimum=np.array([self.n*2,self.n*2,self.need])

    def cost(self,m):
        return [sum(x*y*y for x,y in zip(q.tolist(),m.tolist(),strict=True)) for q in (self.lower,self.upper)]

    def gap(self,m):
        d=(m-self.initial)[:,None]
        l=np.where(d>0,d*self.lo,d*self.hi).sum(0)
        return [*l.tolist(),int((m>1).sum())-self.need]

    def exact(self,rates):
        assert len(rates)==3 and all(isinstance(a,int) and 0<=a<=100000*Q for a in rates)
        u,v,mu=rates
        pen=np.array([(u*a+v*b+Q-1)//Q for a,b in self.hi.tolist()],np.int64)
        m=pick(self.n,self.cap,self.lower,pen,mu)
        loss=sum(c*r*r-s*r for c,r,s in zip(self.lower.tolist(),m.tolist(),pen.tolist(),strict=True))
        bound=loss+2*self.n*(u+v)+mu*(self.need-int((m>1).sum()))
        assert bound<=self.base_cost[1]
        return int(bound),m

    def proposal(self,margin,initial):
        goal=self.minimum.copy().astype(float)
        goal[:2]*=(1.+margin)
        if margin>0:
            goal[2]=min(len(self.c),self.need+math.ceil(margin*self.n/4))
        def f(x):
            m=pick(self.n,self.cap,self.c,x[0]*self.u[:,0]+x[1]*self.u[:,1],x[2])
            obs=np.array([(self.u[:,0]*m).sum(),(self.u[:,1]*m).sum(),(m>1).sum()])
            d=(obs-goal)/self.n
            return x@d-(self.c*(m*m)).sum()/self.n,d
        r=minimize(f,initial,jac=True,method='L-BFGS-B',bounds=[(0.,1.e5)]*3,
                   options=dict(maxiter=75,maxls=40,gtol=1e-10,ftol=1e-13))
        assert np.isfinite(r.x).all() and min(r.x)>=0
        return r.x

    def solve(self):
        x=[50.,50.,5.]
        best=self.initial
        ub=self.base_cost[1]
        dual=-10**100
        assigned=guide=None
        traces=[]
        for margin in (0.,.0001,.0003,.001,.003,.01):
            x=self.proposal(margin,x)
            rates=[round(a*Q) for a in x]
            bound,m=self.exact(rates)
            if bound>dual:
                dual=bound
                guide=rates
            value=self.cost(m)[1]
            slack=self.gap(m)
            traces.append(dict(margin=margin,rates=rates,floor=bound,ceiling=value,slack=slack))
            if min(slack)>=0 and value<ub:
                assigned=rates
                best=m
                ub=value
            if dual>0 and ub<=dual*1.001:
                break
        assert dual<=ub
        cert=dict(N=self.n,needed=self.need,cap=self.cap,history=self.base_cost,
                  integer=self.cost(best),floor=dual,dual=guide,assigned=assigned,
                  slack=self.gap(best),trials=traces)
        return self.check(cert),cert

    def check(self,cert):
        assert cert['history']==self.base_cost
        for k,v in dict(N=self.n,needed=self.need,cap=self.cap).items():
            assert cert[k]==v
        dual=self.exact(cert['dual'])[0]
        assert dual==cert['floor'] and dual<=cert['integer'][1]
        m=self.initial if cert['assigned'] is None else self.exact(cert['assigned'])[1]
        assert self.cost(m)==cert['integer'] and self.gap(m)==cert['slack'] and min(cert['slack'])>=0
        out=self.base.copy()
        out[self.eligible]=m
        assert out.sum()==2*self.n and out.max()<=self.cap and min(out)>=1
        return out
