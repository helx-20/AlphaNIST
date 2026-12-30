"""Fixed-count, positive-probability selection with equal expected additive contributions."""
import numpy as np
from itertools import permutations
from scipy.optimize import minimize

ARMS=('P','R','W','C')
SEED=171160000


def schedule(part):
    assert part in ('pilot','formal')
    return range(1160998,1161000) if part=='pilot' else range(1161000,1161096)


def serial(i):
    assert any(i in schedule(r) for r in ('pilot','formal'))
    return i-1161000+87600


def sequence(i):
    serial(i)
    return tuple(permutations(ARMS))[i%24]


def proportional(x,lower):
    assert x.ndim==1 and len(x)%4==0 and np.all((lower>=.125)&(lower<.25)) and np.isfinite(x).all() and x.min()>0
    m=len(x)//4
    # Piecewise affine in the common multiplier.
    lo,hi=0.,1./np.partition(x,len(x)-m)[len(x)-m]
    for _ in range(54):
        b=(hi+lo)/2
        if np.clip(x*b,lower,1).sum()<m:
            lo=b
        else:
            hi=b
    y=np.clip(.5*(lo+hi)*x,lower,1)
    assert abs(y.mean()-.25)<5.e-13 and y.min()>0
    return y


def optimal(energy,aux,lower):
    """Feasible solution and weak-duality certificate, with one or two moment constraints."""
    x=energy/energy.mean()
    n=len(x)
    f=aux-aux.mean(0)
    sd=f.std(0)
    assert (sd>0.).all() and np.isfinite(sd).all()
    f/=sd
    a=np.column_stack([np.ones(n),f])
    # Normalize the criterion by n in the optimizer. A negative price saturates at one.
    def parts(lam):
        cost=a@lam
        use=np.clip(np.sqrt(x/np.maximum(cost,x)),lower,1.)
        return use,cost
    def obj(lam):
        q,c=parts(lam)
        v=np.mean(x/q+c*(q-.25))
        return -v,(a.T@(.25-q))/n
    z=np.zeros(a.shape[1])
    z[0]=max(1.,(4*np.sqrt(x).mean())**2)
    res=minimize(obj,z,method='BFGS',jac=True,options={'gtol':1e-11,'maxiter':180})
    q,c=parts(res.x)
    # Restore linear equalities and then bounds by mixing toward the strict interior.
    y=q+a@np.linalg.solve(a.T@a,a.T@(.25-q))
    d=np.maximum(.25-y,.25-lower)
    w=min(1.,float(np.min((.25-lower)/d)),.75/max(y.max()-.25,.75))*(1-1.e-12)
    y=.25+(y-.25)*w
    assert np.all(y>=lower) and y.max()<=1 and max(abs(a.T@(y-.25)/n))<1e-11
    bound=np.mean(x/q+c*(q-.25))/4
    ratio=np.mean(x/y)/4
    assert -1e-11<=ratio-bound<2e-5,(res.message,ratio,bound)
    return y,bound


def probabilities(aux,mx):
    assert aux.ndim==2 and aux.shape==(len(mx),3) and mx.ndim==1
    assert np.isfinite(aux).all() and np.isfinite(mx).all() and mx.min()>0 and mx.max()<2.79
    w,s,t=aux.T
    assert ((w>0)&(w<=mx*(32+1e-10))).all()
    mu=s.mean()/32
    sq=t-2*mu*s+32*mu*mu
    assert sq.min()>0
    score=w*np.sqrt(sq)/32
    lower=np.maximum(.125,mx/11.16)
    regular=np.full(len(mx),.25)
    focus=proportional(score,lower)
    cal,bound=optimal(score**2,np.column_stack([s,sq]),lower)
    probs=dict(P=regular,R=regular,W=focus,C=cal)
    costs={k:float(np.mean(score**2/q)/np.mean(score**2)/4) for k,q in probs.items()}
    assert costs['W']<=costs['C']+1e-10 and costs['C']<1.000001
    assert np.min(lower)>=.125 and np.max(lower)<.25
    for q in probs.values():
        assert np.all(q>=lower) and np.all(q<=1.) and abs(q.sum()-len(q)/4.)<1e-8
        assert (mx/(4*q)).max()<2.8
    np.testing.assert_allclose(cal@aux[:,1:],.25*aux[:,1:].sum(0),rtol=1e-11,atol=1e-8)
    return probs,dict(certificate=float(bound),predicted=costs,mean_floor=float(lower.mean()))


def systematic(q,order,u):
    assert len(order)==len(q) and len(q)%4==0
    n=len(q)//4
    assert 0<=u<1 and (q>0).all() and (q<=1.).all()
    cum=q[order].cumsum(dtype=np.float64)
    assert abs(cum[-1]-n)<1.e-8
    cum[-1]=n
    ids=order[np.searchsorted(cum,np.arange(n)+u,side='right')]
    assert len(np.unique(ids))==n
    return ids


def choose(i,r,probs):
    assert tuple(probs)==ARMS and r in (0,1)
    seed=SEED+4*serial(i)
    j=int(np.random.default_rng(seed).integers(4))
    rng=np.random.default_rng(seed+1+r)
    n=len(probs['P'])//4
    perm=rng.permutation(4*n)
    u=float(rng.random())
    ids={'P':np.arange(j*n,(j+1)*n)}
    for k in ARMS[1:]:
        ids[k]=systematic(probs[k],perm,u)
    assert np.array_equal(ids['R'],perm[int(4*u)::4])
    return ids,j,u
