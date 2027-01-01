"""Full fixed-pool variance of a cyclic layout, conditioning on the integer frequencies."""
import numpy as np


def exact(freq, energy, gram, d):
    """Sum of class squared norms, and Gram of class vector sums. Last axis 1..K."""
    f=np.asarray(freq,dtype=np.float64)
    e=np.asarray(energy,dtype=np.float64)
    G=np.asarray(gram,dtype=np.float64)
    k=len(f)
    count=np.arange(1,k+1,dtype=np.float64)
    n=int(f.sum())
    assert (f>=0).all() and (f==f.astype(int)).all() and n%d==0 and n>1 and 1<d<=k
    assert f@count==k*n//d and e.ndim==2 and e.shape[1]==k
    assert G.shape==(len(e),k,k) and (e>=0).all() and np.isfinite(e).all() and np.isfinite(G).all()
    assert not e[:,f==0].any() and not G[:,:,f==0].any()
    np.testing.assert_allclose(G,G.transpose(0,2,1),atol=1.e-12,rtol=2.e-10)
    slots=f*count
    start=np.cumsum(slots)-slots
    phase=(np.arange(k)[:,None]-start)%k
    m=(slots+k-1-phase)//k
    assert (m>=0).all() and (m<=f).all() and (m.sum(1)==n//d).all() and (m.sum(0)==slots).all()
    weight=k/count
    z=weight*m/np.maximum(1,f)-(f>0)
    np.testing.assert_allclose(z.mean(0),0,atol=1.e-14)
    residual=e-G.diagonal(axis1=1,axis2=2)/np.maximum(f,1.)
    assert (residual>=-1.e-6*e-1.e-25).all(),np.min(residual)
    pop=e.sum(1)-G.sum((1,2))/n
    assert (pop>=-1.e-6*e.sum(1)-1.e-25).all()
    ref=(d-1)*np.maximum(0,pop)/(n*(n-1))
    scale=m*(f-m)*weight**2/np.maximum(1.,f*(f-1.))
    within=(np.maximum(0.,residual)@scale.mean(0))/n**2
    between=np.einsum('ij,bjk,ik->b',z,G,z)/(n**2*k)
    assert (between>=-1.e-12*e.sum(1)-1.e-25).all()
    trace=within+np.maximum(between,0.)
    return dict(uniform=ref, shuffled=trace, shift=np.maximum(between,0.),
                total_energy=e.sum(1), squared_sum=G.sum((1,2)), full_energy=e[:,-1])


def columns(counts, energy, vectors, d, k=20):
    c=np.asarray(counts)
    assert c.ndim==1 and c.min()>=1 and c.max()<=k
    bins=np.bincount(c,minlength=k+1)[1:]
    v=np.array([np.bincount(c,weights=x,minlength=k+1)[1:] for x in energy])
    sums=[]
    for x in vectors:
        assert len(x)==len(c)
        y=np.zeros((k,x.shape[1]),np.float64)
        np.add.at(y,c-1,x)
        sums.append(y@y.T)
    assert len(sums)==len(v)
    return bins,v,np.array(sums)


def report(counts, value, sigma, failures, advantage, actor_gram, d, k=20):
    x=np.asarray(sigma,dtype=float)
    assert x.ndim==2 and x.shape[1]==8
    vec=[x,x[:,3:4],failures.reshape(-1,1),advantage.reshape(-1,1)]
    energy=[(z.astype(float)**2).sum(1) for z in vec]
    bins,e,g=columns(counts,energy,vec,d,k)
    ev=np.bincount(counts,weights=value,minlength=k+1)[1:]
    result=exact(bins,np.vstack([ev,e]),np.concatenate([actor_gram[None],g]),d)
    assert np.all(ev>=e[0]-1.e-6*ev-1.e-22)
    return dict(bins=bins.tolist(),**{k:v.tolist() for k,v in result.items()})
