"""Check the one-moment allocations against a primal solver on small examples."""
import numpy as np
from scipy.optimize import minimize
from pick_moments import proposals,data,objective


def test():
    for k in range(24):
        rng=np.random.default_rng(k)
        n=32
        w=rng.uniform(.3,2,size=n)
        a=rng.standard_normal((n,32))*rng.uniform(.2,2,size=(n,1))
        a[-1]-=7
        z=np.stack([32*w,a.sum(1),(a*a).sum(1),w],axis=1)
        arms,b=proposals(z)
        energy,s,q,lo=data(z)
        for t,axes in [('M',[s]),('Q',[q]),('C',[s,q])]:
            x=np.stack([np.ones(n),*[g/np.linalg.norm(g) for g in axes]])
            fit=minimize(lambda y:objective(y,energy),np.full(n,.25),
                       jac=lambda y:-energy/(4*y**2*energy.sum()),
                       bounds=list(zip(lo,np.ones(n))),method='SLSQP',
                       constraints=[dict(type='eq',fun=lambda y:x@(y-.25),jac=lambda y:x)],
                       options={'ftol':1.e-11,'maxiter':300})
            assert fit.success and abs(fit.fun-b[t])<1.e-6
            assert abs(fit.fun-objective(arms[t],energy))<2.e-5
    print('72 direct constrained quadratic-over-linear comparisons passed')


if __name__=='__main__':
    test()
