"""Known KKT solutions, direct constrained optimization and rejection of invalid allocations."""
import numpy as np
from scipy.optimize import minimize
from devcap_cap import capped
from devcap_audit import certificate
from pick_select import systematic,proportional


def fails(fn,*args):
    try:fn(*args)
    except AssertionError:return
    raise AssertionError("invalid input accepted")


def check(x,sq,l,h):
    q=capped(x,sq,l,h)
    assert abs(q.sum()-len(q)/4)<1.e-8 and q@sq<=h*sq.sum()+1.e-9*sq.sum()
    assert (q>=l).all() and q.max()<=1
    b=certificate(q,x,sq,l,h)
    e=x**2
    value=np.mean(e/q)/e.mean()/4
    assert abs(value-b)<1.e-7
    w=proportional(x,l)
    if w@sq<=h*sq.sum():
        np.testing.assert_array_equal(q,w)
    else:
        np.testing.assert_allclose(q@sq,h*sq.sum(),rtol=1.e-10)
    return q,value


def test():
    rng=np.random.default_rng(979509)
    for h in [.375,.5]:
        z=np.ones(16)
        l=z*.125
        for x,f in [(z,z),(z,np.arange(16)+1.),(np.arange(16)+1.,z),
                    (np.r_[np.ones(2)*100,z[2:]],z),
                    (np.r_[100.,z[1:]],np.r_[10000.,z[1:]])]:
            check(x,f,l,h)
        # Shape the first two rows into a two-level exactly solvable problem.
        sq=np.r_[np.full(2,100.),np.ones(14)]
        x=np.sqrt(sq)
        q,value=check(x,sq,l,h)
        p=(h*sq.sum()-4)/(2*99)
        np.testing.assert_allclose(q,np.r_[np.full(2,p),np.full(14,(4-2*p)/14)],atol=1.e-10)
        fails(certificate,np.full(16,.25),x,sq,l,h)
        fails(certificate,proportional(x,l),x,sq,l,h)
        fails(capped,x,sq,l,1.)
        fails(capped,x,sq,l*2,h)
        fails(capped,x,np.zeros(16),l,h)
        for n in (12,32):
            for i in range(24):
                floor=rng.uniform(.125,.22,n)
                sq=rng.lognormal(0,2.5,n)
                score=rng.uniform(.25,2,n)*np.sqrt(sq)
                q,value=check(score,sq,floor,h)
                order=rng.permutation(n)
                ids=systematic(q,order,rng.random())
                assert len(set(ids))==n//4
                t,_=check(score[order]*12.,sq[order]/64,floor[order],h)
                np.testing.assert_allclose(t,q[order],atol=1.e-9)
                e=score**2/(4*(score**2).sum())
                s=sq/sq.sum()
                ref=minimize(lambda a:(sum(e/a),-e/a**2),np.full(n,.25),jac=True,
                    method='SLSQP',bounds=list(zip(floor,np.ones(n))),
                    constraints=[dict(type='eq',fun=lambda a:a.sum()-n/4,jac=lambda a:np.ones(n)),
                                 dict(type='ineq',fun=lambda a:h-a@s,jac=lambda a:-s)],
                    options=dict(maxiter=300,ftol=1.e-11))
                assert ref.success,ref.message
                np.testing.assert_allclose(value,ref.fun,atol=5.e-8,rtol=0)
    print('96 independent primal solves, known optima, row permutations, infeasible and suboptimal inputs checked')


if __name__=='__main__':
    test()
