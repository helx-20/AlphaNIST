"""Fixed-count, positive-probability selection with equal expected additive contributions."""
import numpy as np
from itertools import permutations
from pick_select import optimal,proportional,systematic

ARMS=('P','R','W','M')
SEED=171187000


def schedule(part):
    assert part in ('pilot','formal')
    return range(1187998,1188000) if part=='pilot' else range(1188000,1188096)


def serial(i):
    assert any(i in schedule(r) for r in ('pilot','formal'))
    return i-1188000+94600


def sequence(i):
    serial(i)
    return tuple(permutations(ARMS))[i%24]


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
    cal,bound=optimal(score**2,s[:,None],lower)
    probs=dict(P=regular,R=regular,W=focus,M=cal)
    costs={k:float(np.mean(score**2/q)/np.mean(score**2)/4) for k,q in probs.items()}
    assert costs['W']<=costs['M']+1e-10 and costs['M']<1.000001
    assert np.min(lower)>=.125 and np.max(lower)<.25
    for q in probs.values():
        assert np.all(q>=lower) and np.all(q<=1.) and abs(q.sum()-len(q)/4.)<1e-8
        assert (mx/(4*q)).max()<2.8
    np.testing.assert_allclose(cal@aux[:,1:2],.25*aux[:,1:2].sum(0),rtol=1e-11,atol=1e-8)
    return probs,dict(certificate=float(bound),predicted=costs,mean_floor=float(lower.mean()))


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
