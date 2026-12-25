"""Power sensitivity for collecting multiple ages on each of the same paired batches."""
from pathlib import Path
from statistics import NormalDist
import sys,json
import numpy as np
from quota_explore import load,PLANS,CAPS,AGES,SOURCE

CANDIDATES=3392
SCHEDULES=(PLANS[0],PLANS[2])
MEASURES=('raw','adam')


def diff(y):
    """Input C, V, D_A, G_A, D_B, G_B. Return B minus A and B minus zero."""
    c,v,da,ga,db,gb=np.moveaxis(y,-1,0)
    a=(c+da)*(v-ga)/(c*v)
    b=(c+db)*(v-gb)/(c*v)
    return np.stack((b-a,b-1.),-1)


def slope(x):
    """Analytic gradients of the two contrasts with respect to the six inputs."""
    c,v,da,ga,db,gb=x
    def jac(d,g,arm):
        h=np.zeros(6)
        h[0]=-d*(1-g/v)/c**2
        h[1]=(1+d/c)*g/v**2
        h[arm]=(1-g/v)/c
        h[arm+1]=-(1+d/c)/v
        return h
    a=jac(da,ga,2)
    b=jac(db,gb,4)
    return np.stack((b-a,b))


def noise(a,j):
    # Two separate GPU pairs by 32 blocks per age. Each new block has only one reference.
    x=np.zeros((*a.shape[:-1],6))
    x[...,:2]=a[...,[0,1+j]]
    for t in range(4):
        for u,plan in enumerate(SCHEDULES):
            i=CAPS.index(plan[t])-1
            x[:,t,:,2+2*u:4+2*u]=a[:,t,:,[3+i,6+3*j+i]].transpose(1,2,0)*(3840/CANDIDATES)
    m=x.mean((0,2))
    pop=m.sum(0)
    pop[:2]/=4.
    deriv=slope(pop)
    for k in range(6):
        h=max(abs(pop[k]),1.e-10)*1.e-5
        e=np.eye(6)[k]*h
        np.testing.assert_allclose(deriv[:,k],(diff(pop+e)-diff(pop-e))/(2*h),rtol=3.e-5,atol=1.e-9)
    center=x-x.mean(2,keepdims=True)
    # Scenarios retain the four ages' observed spread but cannot identify their correlation.
    # First two columns form ONE reference; remaining columns account for all decisions.
    ref=center[...,:2]@deriv[:,:2].T
    gain=center[...,2:]@deriv[:,2:].T
    def sd(q):
        return np.sqrt(np.sum(q*q,axis=(0,2))/(2*31))
    vr=sd(ref)
    vg=sd(gain)
    independent=np.sqrt((vr*vr).mean(0)+(vg*vg).sum(0))
    aligned=np.sqrt((vr*vr).mean(0))+vg.sum(0)
    assert (aligned>=independent).all()
    return dict(point=diff(pop).tolist(),baseline=pop.tolist(),
                ref_sd=vr.tolist(),age_sd=vg.tolist(),independent=independent.tolist(),aligned=aligned.tolist())


def run(path):
    a,_,_=load(path/'expand76formal.json')
    rows={key:noise(a,k) for k,key in enumerate(MEASURES)}
    critical=NormalDist().inv_cdf(1.-.05/(2*6))
    half={str(n):{k:{mode:(critical*np.asarray(stats[mode])/np.sqrt(n)).tolist()
             for mode in ('independent','aligned')} for k,stats in rows.items()} for n in (128,256,384,512)}
    return dict(source=SOURCE,ages=AGES,plans=SCHEDULES,openings=CANDIDATES,
                comparisons=['tilted_minus_even','tilted_minus_plain'],rows=rows,critical=critical,half=half)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=1,allow_nan=False))
