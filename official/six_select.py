"""Six fixed-size choices. Random permutations and grid offsets are shared across arms."""
import numpy as np
from pick_select import optimal,proportional,systematic
from devcap_cap import capped

ARMS=('R','W','M','H','L','U')
BASE=1135800
ACTOR='3cacce8ec307045c3f9562a98d67240dbee66bc54d3773d88d2ed829c6c7dc7d'
NETS='8e8654cb5270bd7192cc901ad4b80bc006ad7050428bde05944a4b05da5a5ece'
TABLE='d496b32900e6fdea8f96a8a786a0268ac1ab44873bf85d3cb6ece6bf82ec6dac'
RATIO='f14c24e9fb8919fe24b37b1a19fd67a67f0d5da8d2cf36c1a9024ba87e1a8250'
CODE='a37f84f43e9a2c0dde79572310b156240b83478e'


def schedule(part,g):
    assert part in ('pilot','formal') and g in (0,2,4,6)
    if part=='pilot':
        assert g==0
        return BASE-9,1024,range(BASE-2,BASE)
    return BASE-8+g//2,16384,range(BASE+24*g,BASE+24*g+48)


def serial(i):
    assert BASE-2<=i<BASE+192
    return 95100+i-BASE


def sequence(i):
    j=(serial(i)//6)%2
    arms=ARMS[::-1] if j else ARMS
    k=serial(i)%6
    return arms[k:]+arms[:k]


def probabilities(aux,mx):
    assert aux.dtype==mx.dtype==np.float64 and aux.shape==(len(mx),3) and mx.ndim==1
    assert np.isfinite(aux).all() and np.isfinite(mx).all() and mx.min()>0 and mx.max()<2.79
    w,s,t=aux.T
    assert ((w>0)&(w<=mx*(32+1e-10))).all()
    mu=s.mean()/32
    sq=t-2*mu*s+32*mu*mu
    assert sq.min()>0
    score=w*np.sqrt(sq)/32
    lower=np.maximum(.125,mx/11.16)
    focus=proportional(score,lower)
    cal,bound=optimal(score**2,s[:,None],lower)
    probs=dict(R=np.full(len(mx),.25),W=focus,M=cal,H=(focus+cal)/2,
               L=capped(score,sq,lower,.375),U=capped(score,sq,lower,.5))
    costs={k:float(np.mean(score**2/q)/np.mean(score**2)/4) for k,q in probs.items()}
    share={k:float(q@sq/sq.sum()) for k,q in probs.items()}
    assert share['L']<=.375000001 and share['U']<=.500000001
    assert costs['W']<=costs['H']+1e-9 and costs['H']<=(costs['M']+costs['W'])/2+1e-9
    assert costs['W']<=costs['U']+1e-9 and costs['U']<=costs['L']+1e-9
    assert max(costs.values())<1.000001
    for q in probs.values():
        assert np.all(q>=lower) and np.all(q<=1.) and abs(q.sum()-len(q)/4.)<1.e-8
        assert (mx/(4*q)).max()<2.8
    np.testing.assert_allclose(cal@s,.25*s.sum(),rtol=1e-11,atol=1e-8)
    return probs,dict(certificate=float(bound),predicted=costs,mean_floor=float(lower.mean()),share=share)


def choose(i,r,probs):
    assert tuple(probs)==ARMS and r in (0,1)
    seed=97192400+4*serial(i)+r
    rng=np.random.default_rng(seed)
    n=len(probs['R'])//4
    perm=rng.permutation(4*n)
    u=float(rng.random())
    ids={k:systematic(probs[k],perm,u) for k in ARMS}
    assert np.array_equal(ids['R'],perm[int(4*u)::4])
    return ids,seed,u
