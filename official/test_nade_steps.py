"""Finite examples for the state-wise identity. No rollout data or model required."""
from itertools import product
from math import isclose


def close(x,y):
    assert isclose(x,y,rel_tol=1e-11,abs_tol=1e-13),(x,y)


def branches(p,f,gamma,error):
    # f[a] is the success probability after action a. No terminal at the first step.
    for a,q in enumerate((p,1-p)):
        score=(a==0)-p
        next_value=f[a]+(1-2*a)*error
        for success,r in enumerate((1-f[a],f[a])):
            yield q*r,score,gamma*success,gamma*next_value-.37,success


def check():
    for p,gamma,eps,f in product((.2,.5,.75),(.91,1.),(0.,.15),
                                  ((.5,.5),(.99,.99),(1.,.98),(.15,.91))):
        b=list(branches(p,f,gamma,eps))
        close(sum(row[0] for row in b),1)
        close(sum(row[0]*row[1] for row in b),0)
        m=[]
        for k in (2,3):  # Full discounted return and last-step TD residual
            single=sum(x[0]*x[1]*x[k] for x in b)
            paired=sum(x[0]*y[0]*(x[1]-y[1])*(x[k]-y[k])/2 for x,y in product(b,repeat=2))
            close(single,paired)
            m.append(paired)
        close(m[0],p*(1-p)*gamma*(f[0]-f[1]))
        close(m[1]-m[0],2*p*(1-p)*gamma*eps)
        if p==.5 and f[0]==f[1]:
            close(m[1],gamma*eps/2)
        if f==(.5,.5):
            close(sum(x[0]*y[0] for x,y in product(b,repeat=2) if x[4]!=y[4]),.5)
    # At p=.5, forcing opposite draws doubles the contrast for a deterministic outcome.
    close((.5-(-.5))*(1.-0.)/2,2*(.5*(1-.5)))
    print("48 state examples, independent pairs, critic bias and a counterexample checked")


if __name__=="__main__":
    check()
