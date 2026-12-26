"""Effect of action innovations on per-step gradient variance, with and without copies."""
import numpy as np
from control_stats import trace,COUNT,AXES

NAMES=('N','B','H','BH')
TESTS=('H0-N0','BH0-B0','B0-N0','BH0-H0','H1-N1','BH1-B1','B1-N1','BH1-H1',
       'N1-N0','B1-B0','H1-H0','BH1-BH0','delta_H','delta_BH','H1-N0','BH1-N0')
MAIN=('H1-N1','H1-H0')
BOTH=('BH1-B1','BH1-H1','BH1-BH0')
REPS=10000
SEED=7625401
COEF=np.array([[1.,0.,0.],[1.,-1.,0.],[1.,0.,-1.],[1.,-1.,-1.]])


def scores(x):
    assert x.ndim==2 and x.shape[1]==COUNT==49 and np.isfinite(x).all()
    nr,nc=x[:,0,None],x[:,7,None]
    assert min(nr.min(),nc.min())>0.
    C=x[:,1,None]/nr
    D=x[:,26,None]/nc
    V=trace(x[:,8:26],COEF)/nr[:,None]
    G=trace(x[:,27:45],COEF)/nc[:,None]
    np.testing.assert_allclose(V[:,0],x[:,2:4]/nr,rtol=1.e-10,atol=1.e-10)
    a=C[:,None]*V
    b=(C+D)[:,None]*(V-G)
    assert min(a.min(),b.min())>0. and D.min()>=0.
    j={tag+str(idx):z[:,i] for i,tag in enumerate(NAMES) for idx,z in enumerate((a,b))}
    gap=[]
    components={}
    for k in TESTS:
        if k in ('delta_H','delta_BH'):
            i,h=(2,0) if k=='delta_H' else (3,1)
            change=((b[:,i]-a[:,i])-(b[:,h]-a[:,h]))/a[:,0]
            cost=D*(V[:,i]-V[:,h])/a[:,0]
            saved=-(C+D)*(G[:,i]-G[:,h])/a[:,0]
            np.testing.assert_allclose(change,cost+saved,rtol=0.,atol=1.e-12)
            components[k]=np.stack((cost,saved),axis=1)
            gap.append(change)
        else:
            left,right=k.split('-')
            gap.append((j[left]-j[right])/a[:,0])
    # Both controls enter with the same sign. This identity retains their covariance.
    cross0=x[:,8:26].reshape(-1,2,3,3)[:,:,1,2]/nr
    cross1=x[:,27:45].reshape(-1,2,3,3)[:,:,1,2]/nc
    for value,z in [(V,cross0),(G,cross1)]:
        err=(value[:,3]-value[:,2]-value[:,1]+value[:,0]-2*z)/V[:,0]
        np.testing.assert_allclose(err,0.,rtol=0.,atol=1.e-12)
    return np.stack(gap,axis=1),j,C,D,V,G,components


def bootstrap(x):
    assert x.shape==(192,COUNT)
    rng=np.random.default_rng(SEED)
    sample=np.zeros((REPS,COUNT))
    for a in np.split(x,2):
        sample+=rng.multinomial(96,np.full(96,1/96.),size=REPS)@a
    real=scores(x.sum(0,keepdims=True))[0][0]
    sim=scores(sample)[0]
    assert sim.shape==(REPS,len(TESTS),2) and np.isfinite(sim).all()
    se=sim.std(axis=0,ddof=1)
    active=se>1.e-14
    assert active.any()
    k=float(np.quantile(np.max(np.abs((sim[:,active]-real[active])/se[active]),1),.95))
    assert k>0. and np.isfinite(k)
    results={}
    for i,name in enumerate(TESTS):
        results[name]={}
        for j,scale in enumerate(AXES):
            val,err=map(float,(real[i,j],se[i,j]))
            joint=[val-k*err,val+k*err] if active[i,j] else None
            results[name][scale]=dict(value=val,se=err,joint=joint)
    tests={}
    for key in TESTS:
        raw,adam=[results[key][a]['joint'] for a in AXES]
        tests[key]=raw is not None and adam is not None and raw[1]<0. and adam[0]<=0.
    return dict(values=results,seed=SEED,draws=REPS,critical=k,defined=int(active.sum()),
                family=real.size,checks=tests,passed=all(tests[t] for t in MAIN),
                combined=all(tests[t] for t in BOTH))


def describe(x,formal):
    x=np.asarray(x,dtype=float)
    assert x.shape==(192 if formal else 4,COUNT)
    total=x.sum(0)
    gap,j,C,D,V,G,parts=scores(total[None,:])
    energy={label:dict(expected=float(total[k]),observed=float(total[k+1]))
            for label,k in [('ref',45),('pair',47)]}
    cross={label:(total[k:k+18].reshape(2,3,3)[:,1,2]/total[d]).tolist()
           for label,k,d in [('ref',8,0),('pair',27,7)]}
    return dict(reference=int(total[0]),openings=int(total[7]),C=float(C[0,0]),D=float(D[0,0]),
                V=V[0].tolist(),G=G[0].tolist(),energy=energy,cross=cross,
                components={k:v[0].tolist() for k,v in parts.items()},
                costs={k:v[0].tolist() for k,v in j.items()},measure=x.tolist(),
                stats=bootstrap(x) if formal else None)
