"""Baseline/splitting interaction with paired simultaneous intervals and fixed controls."""
import numpy as np

NAMES=('N','M','K','B')
AXES=('raw','adam')
TESTS=('B0-N0','B0-M0','B0-K0','K0-N0','B1-N1','B1-M1','B1-K1','K1-N1',
       'N1-N0','K1-K0','B1-B0','interaction','B1-N0','B1-uniform')
MAIN=('B1-N1','B1-K1','B1-B0')
REPS=10000
SEED=7625391
COUNT=49


def coefficients(fit):
    return np.array([[1.,0.,0.],[1.,-fit['weighted'],0.],[1.,-fit['constant'],0.],[1.,0.,-1.]])


def trace(g,c):
    assert g.ndim==2 and g.shape[1]==18
    mat=g.reshape(-1,2,3,3)
    np.testing.assert_allclose(mat,mat.swapaxes(-2,-1),rtol=0,atol=1.e-10)
    return np.einsum('iabc,jb,jc->ija',mat,c,c)


def scores(x,fit):
    assert x.ndim==2 and x.shape[1]==COUNT and np.isfinite(x).all()
    nr,nc=x[:,0,None],x[:,7,None]
    assert min(nr.min(),nc.min())>0.
    c=coefficients(fit)
    C=x[:,1,None]/nr
    D=x[:,26,None]/nc
    V=trace(x[:,8:26],c)/nr[:,None]
    G=trace(x[:,27:45],c)/nc[:,None]
    np.testing.assert_allclose(V[:,0],x[:,2:4]/nr,rtol=1.e-10,atol=1.e-10)
    a=C[:,None]*V
    b=(C+D)[:,None]*(V-G)
    uni=x[:,4:5]*x[:,5:7]/(nr*nr)
    assert min(a.min(),b.min(),uni.min())>0. and D.min()>=0.
    j={tag+str(idx):z[:,i] for i,tag in enumerate(NAMES) for idx,z in enumerate((a,b))}
    gap=[]
    for k in TESTS:
        if k=='interaction':
            t=(b[:,3]-a[:,3])-(b[:,0]-a[:,0])
            dV=V[:,3]-V[:,0]
            dG=G[:,3]-G[:,0]
            np.testing.assert_allclose(t/a[:,0],((C+D)*(dV-dG)-C*dV)/a[:,0],rtol=0.,atol=1.e-12)
            gap.append(t/a[:,0])
        elif k=='B1-uniform':
            gap.append(b[:,3]/uni-1.)
        else:
            left,right=k.split('-')
            gap.append((j[left]-j[right])/a[:,0])
    return np.stack(gap,axis=1),j,C,D,V,G,uni


def bootstrap(x,fit):
    assert x.shape==(192,COUNT)
    rng=np.random.default_rng(SEED)
    sample=np.zeros((REPS,COUNT))
    for a in np.split(x,2):
        sample+=rng.multinomial(96,np.full(96,1/96.),size=REPS)@a
    real=scores(x.sum(0,keepdims=True),fit)[0][0]
    sim=scores(sample,fit)[0]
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
    for key in (*MAIN,'interaction'):
        raw,adam=[results[key][a]['joint'] for a in AXES]
        tests[key]=raw is not None and adam is not None and raw[1]<0. and adam[0]<=0.
    return dict(values=results,seed=SEED,draws=REPS,critical=k,defined=int(active.sum()),
                family=real.size,checks=tests,passed=all(tests[t] for t in MAIN))


def describe(x,fit,formal):
    x=np.asarray(x,dtype=float)
    assert x.shape==(192 if formal else 4,COUNT)
    total=x.sum(0)
    gap,j,C,D,V,G,uni=scores(total[None,:],fit)
    diag={}
    for label,offset,d,start in [('ref',8,0,45),('pair',27,7,47)]:
        whole=total[offset:offset+18].reshape(2,3,3)[0]
        col=np.array([whole[1,1],whole[2,2]])
        row=total[start:start+2]
        diag[label]=dict(actual=(col/total[d]).tolist(),diagonal=(row/total[d]).tolist(),
                         difference=((col-row)/(total[d]*V[0,0,0])).tolist())
    return dict(reference=int(total[0]),openings=int(total[7]),C=float(C[0,0]),D=float(D[0,0]),
                V=V[0].tolist(),G=G[0].tolist(),uniform=uni[0].tolist(),diagonal=diag,
                costs={k:v[0].tolist() for k,v in j.items()},measure=x.tolist(),
                stats=bootstrap(x,fit) if formal else None)
