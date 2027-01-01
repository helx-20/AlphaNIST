"""Exact conditional dispersion over within-block permutations and the shift of the entire schedule."""
import numpy as np


def kernel(sizes,b,K,order):
    """Return [profile,class] for each block's coefficient sum of squares and mean tail covariance."""
    b=np.asarray(b,dtype=float)
    assert b.ndim==2 and b.shape[1]==K and sorted(order)==list(range(K))
    assert sizes.shape==(K,) and sizes.min()>=0
    mat=np.zeros_like(b)
    mat[:,order]=b
    x=np.arange(K)
    cycle=(x[None,:]-x[:,None])%K
    ticket=mat[:,cycle]
    sq=[]; tail=[]; left=[]
    first=0
    for c,m in enumerate(sizes,1):
        ix=(first+np.arange(c*K))%K
        z=ticket[:,:,ix].reshape(len(b),K,K,c).sum(-1)*(K/c)-b.sum(-1)[:,None,None]
        assert np.max(np.abs(z.sum(-1)))<1.e-10 and np.max(np.abs(z.mean(1)))<1.e-10
        sq.append(np.square(z).sum(-1).mean(1))
        r=m%K
        a=z[:,:,:r]
        u=a.sum(-1)/max(r,1)
        left.append(np.square(a-u[:,:,None]).sum(-1).mean(1)/max(1,r-1))
        tail.append(u)
        first+=m*c
    assert first%K==0
    T=np.stack(tail,axis=2)
    return (np.stack(sq,axis=1),np.stack(left,axis=1),T.transpose(0,2,1)@T/K)


def checked(v,scale,rel=2.e-6):
    if not (np.isfinite(v).all() and np.all(v >= -rel*scale-1.e-19)):
        raise ValueError(('invalid variance',np.min(v/np.maximum(scale,1.e-20))))
    return np.maximum(0.,v)


def calculate(f,b,order,energy,gram,residual):
    """Tally the same conditional tail for the original and the ordered estimator.

    energy[part,field,class], gram[part,field,class,class] of class sums.
    Part 0 is bulk, 1 tail. residual[scheme,field,class] sums squared deviations inside full blocks.
    """
    f=np.asarray(f,dtype=np.int64)
    K=len(f)
    n=int(f.sum())
    assert n>0 and energy.shape[:1]==(2,) and energy.shape[2]==K
    assert gram.shape==(*energy.shape,K) and residual.shape[1:]==energy.shape[1:]
    assert (energy>=0.).all() and (residual>=0.).all()
    sq,left,tail=kernel(f,b,K,order)
    sizes=np.stack((f//K*K,f%K))
    diag=gram.diagonal(axis1=2,axis2=3)
    inside=checked(energy-diag/np.maximum(1,sizes[:,None,:]),energy)
    within=left@inside[1].T
    center=np.einsum('hij,bij->hb',tail,gram[1])
    border=within+checked(center,np.einsum('hij,bij->hb',np.abs(tail),np.abs(gram[1])))
    base=(sq*(f//K)/np.maximum(1,sizes[0]-1))@inside[0].T
    ordered=np.einsum('hi,sbi->shb',sq/(K-1),residual)
    ref=(base+border)/n**2
    new=(ordered+border)/n**2
    # For any partition, within-block squared deviations cannot exceed within-class squared deviations.
    assert (residual<=inside[0][None]+3.e-5*energy[0]+1.e-12).all()
    return np.concatenate([ref[None],new],axis=0),border/n**2
