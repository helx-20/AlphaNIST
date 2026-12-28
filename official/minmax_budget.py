"""Minimax concentration over early, other and all ordered disagreements.

The search uses floating point. The witness is checked with integers and no LP solver.
"""
import numpy as np
from even_budget import Q,G,Budget,pick


def normalized(h,m,active):
    """Rows bracket N*d^2 / sum_j (d_j*m_j)^2. The all column includes the cross term."""
    n=h[:,0]
    f=h[:,1:].sum(1)
    den=n*(n-1)
    e=h[:,1]
    out=[]
    for col in (e,f-e,f):
        x=col*(n-f)
        low=[int(a)*G//int(b) for a,b in zip(x,den,strict=True)]
        high=[(int(a)*G+int(b)-1)//int(b) for a,b in zip(x,den,strict=True)]
        a=sum((z*t)**2 for z,t in zip(low,m.tolist(),strict=True))
        b=sum((z*t)**2 for z,t in zip(high,m.tolist(),strict=True))
        assert b>=a>0
        L=[Q*len(m)*z*z//b for z in low]
        H=[(Q*len(m)*z*z+a-1)//a for z in high]
        out.append((L,H))
    z=np.array(out,np.int64).transpose(1,2,0)
    assert np.all(z[1]>=z[0]) and np.max(z[1]-z[0])<=3 and (z[:,~active,:]==0).all()
    return z[:,active,:]


def simplex(weights):
    w=np.clip(np.asarray(weights),0.,1.)
    s=Q*w/w.sum()
    d=np.floor(s).astype(np.int64)
    d[np.argsort(-(s-d),kind='stable')[:Q-d.sum()]]+=1
    assert d.sum()==Q and min(d)>=0
    return d.tolist()


class Portfolio(Budget):
    def __init__(self,h,m):
        super().__init__(h,m)
        self.floor,self.ceil=normalized(h,m,self.eligible)
        self.r=.5*(self.floor+self.ceil)/Q
        assert int(self.ceil.max())*self.cap**2<2**61
        assert all(a<=Q*self.n<=b for a,b in zip(*self.pay(self.initial),strict=True))

    def pay(self,m):
        s=m*m
        return [[sum(v*t for v,t in zip(col.tolist(),s.tolist(),strict=True)) for col in z.T]
                for z in (self.floor,self.ceil)]

    def exact_plan(self,settings):
        w,rates=settings
        assert len(w)==len(rates)==3 and sum(w)==Q
        assert all(type(x)==int and 0<=x<=Q for x in w)
        assert all(type(x)==int and 0<=x<=100000*Q for x in rates)
        a,b,c=w
        u,v,mu=rates
        cost=np.array([(a*s+b*t+c*l)//Q for s,t,l in self.floor.tolist()],np.int64)
        pen=np.array([(u*s+v*t+Q-1)//Q for s,t in self.hi.tolist()],np.int64)
        m=pick(self.n,self.cap,cost,pen,mu)
        x=sum(z*t*t-y*t for z,t,y in zip(cost.tolist(),m.tolist(),pen.tolist(),strict=True))
        lower=x+2*self.n*(u+v)+mu*(self.need-int((m>1).sum()))
        assert lower<=Q*self.n
        return lower,m

    def row(self,m):
        sq=m*m
        values=(self.r*sq[:,None]).sum(0)
        credits=(self.u*m[:,None]).sum(0)
        gains=self.minimum-np.r_[credits,(m>1).sum()]
        return np.r_[values,gains]/self.n

    def oracle(self,x):
        assert x.shape==(6,) and np.all(x>=0)
        c=self.r[:,0]*x[0]+self.r[:,1]*x[1]+self.r[:,2]*x[2]
        m=pick(self.n,self.cap,c,x[3]*self.u[:,0]+x[4]*self.u[:,1],x[5])
        return m,self.row(m)

    def search(self,margin):
        """Cutting planes for the concave, piecewise linear multiplier objective."""
        from scipy.optimize import linprog
        # Only the proposal search uses a slightly tighter target. The proof always uses M.
        tighten=np.r_[np.zeros(3),2*margin,2*margin,min(margin/4,(len(self.c)-self.need)/self.n)]
        cuts=[self.row(self.initial)+tighten]
        x=np.r_[np.ones(3)/3,np.zeros(3)]
        record=[]
        for step in range(120):
            m,r=self.oracle(x)
            d=r+tighten
            cuts.append(d)
            record.append((float(x@d),x.copy(),r.copy()))
            res=linprog(c=[0.]*6+[-1.],
                        A_ub=np.c_[-np.array(cuts),np.ones(len(cuts))],b_ub=np.zeros(len(cuts)),
                        A_eq=np.array([[1.,1.,1.,0.,0.,0.,0.]]),b_eq=[1.],
                        bounds=[(0.,1.)]*3+[(0.,1000.)]*3+[(None,None)],method='highs')
            assert res.success,res.message
            if -res.fun-max(v[0] for v in record)<1.e-8:
                break
            x=np.clip(res.x[:6],0.,1000.)
        it=max(range(len(record)),key=lambda i:record[i][0])
        chosen={it}
        feasible=[i for i,(_,_,r) in enumerate(record) if np.max(r[3:])<=0]
        if feasible:
            chosen.add(min(feasible,key=lambda i:max(record[i][2][:3])))
        params=[]
        for k in sorted(chosen):
            x=record[k][1]
            params.append([simplex(x[:3]),[round(float(a*Q)) for a in x[3:]]])
        return len(record),params

    def solve(self):
        best=Q*self.n
        lb=-10**100
        choice=guide=None
        history=[]
        for margin in (0.,.0001,.0003,.001,.003,.01):
            it,plans=self.search(margin)
            for p in plans:
                lower,m=self.exact_plan(p)
                if lower>lb:
                    lb=lower
                    guide=p
                slack=self.gap(m)
                z=self.pay(m)
                ub=max(z[1])
                if min(slack)>=0 and ub<best:
                    best=ub
                    choice=p
                history.append(dict(margin=margin,iterations=it,settings=p,slack=slack,upper=ub,lower=lower))
            if lb>0 and best<=lb*1.002:
                break
        base=self.initial if choice is None else self.exact_plan(choice)[1]
        cert=dict(N=self.n,needed=self.need,cap=self.cap,integer=self.pay(base),
                  floor=lb,upper=best,dual=guide,assigned=choice,slack=self.gap(base),trials=history)
        return self.check(cert),cert

    def check(self,cert):
        assert cert['N']==self.n and cert['needed']==self.need and cert['cap']==self.cap
        lb=self.exact_plan(cert['dual'])[0]
        selected=cert['assigned']
        m=self.initial if selected is None else self.exact_plan(selected)[1]
        cost=self.pay(m)
        assert cost==cert['integer'] and self.gap(m)==cert['slack'] and min(cert['slack'])>=0
        ub=Q*self.n if selected is None else max(cost[1])
        assert lb==cert['floor'] and ub==cert['upper'] and lb<=ub<=Q*self.n
        result=self.base.copy()
        result[self.eligible]=m
        assert result.sum()==2*self.n and result.min()>=1 and result.max()<=self.cap
        return result
