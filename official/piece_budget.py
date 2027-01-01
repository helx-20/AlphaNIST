"""A fixed-pool calculation on 32-step columns. The scalar is centered advantage, not a policy gradient."""
import numpy as np


def counts(v,d,k=20):
    """Minimize sum(v/n) over integer n >= 1; the same n is used by all rows of a column."""
    v=np.asarray(v,dtype=float)
    assert v.ndim==1 and np.isfinite(v).all() and min(v)>=0 and 1<=d<=k and v.size*k%d==0
    left=v.size*k//d-v.size
    n=np.ones_like(v,dtype=np.int64)
    if left:
        x=np.arange(1,k,dtype=float)
        bids=(v[:,None]/(x*(x+1))).ravel()
        if not bids.any():
            n+=left//len(v)
            n[:left%len(v)]+=1
        else:
            cut=np.partition(bids,len(bids)-left)[len(bids)-left]
            n+=(bids.reshape(len(v),-1)>cut).sum(1)
            needed=left+len(v)-n.sum()
            if needed:
                if cut==0.:
                    zero=np.flatnonzero(v==0.)
                    assert len(zero) and needed<=(k-1)*len(zero)
                    n[zero]+=needed//len(zero)
                    n[zero[:needed%len(zero)]]+=1
                else:
                    ties=np.flatnonzero(bids==cut)[:needed]//(k-1)
                    n+=np.bincount(ties,minlength=len(v))
    assert min(n)>=1 and max(n)<=k and n.sum()==v.size*k//d
    top=np.max(v[n<k]/(n[n<k]*(n[n<k]+1)),initial=0.)
    floor=np.min(v[n>1]/(n[n>1]*(n[n>1]-1)),initial=np.inf)
    assert top<=floor+1.e-12*max(1.,floor)
    return n


def energy(a,b,w=32):
    """Column sums and sums of squares after subtracting the full-pool mean."""
    a,b=np.array(a,float),np.array(b,float)
    assert a.shape==b.shape and a.ndim==1
    mean=a.sum()/(len(a)*w)
    s=a-w*mean
    v=b-2*mean*a+w*mean**2
    assert np.isfinite(v).all() and np.min(v-s*s/w)>=-1.e-10*max(1.,v.max())
    return s,np.maximum(v,0.)


def exact(s,v,c,d,w=32,k=20):
    """Exact variance over independent within-count shuffles and one uniform cyclic offset."""
    n=len(c)*w
    assert c.shape==s.shape==v.shape and c.min()>0 and c.max()<=k
    assert n%d==0 and d*c.sum()==k*len(c)
    freq=np.bincount(c,minlength=k+1)[1:]*w
    lin=np.bincount(c,weights=s,minlength=k+1)[1:]
    sq=np.bincount(c,weights=v,minlength=k+1)[1:]
    use=freq>0
    g,f,S,V=np.arange(1,k+1)[use],freq[use],lin[use],sq[use]
    size=g*f
    begin=np.cumsum(size)-size
    r=(np.arange(k)[None,:]-begin[:,None])%k
    m=(size[:,None]+k-1-r)//k
    assert (m.sum(0)==n//d).all() and np.array_equal(m.sum(1),size)
    # A fixed phase draws m without replacement from f rows of this frequency.
    alpha=k/g
    centered=(alpha[:,None]*m/f[:,None]-1.)
    mean=(centered*S[:,None]).sum(0)
    variance=(alpha[:,None]**2*m*(f[:,None]-m)/f[:,None]/np.maximum(f-1,1)[:,None]*
              np.maximum(V-S**2/f,0)[:,None]).sum(0)
    assert abs(mean.mean())<1.e-9*max(1.,np.abs(s).sum())
    ref=(d-1)*(v.sum()-s.sum()**2/n)/(n*(n-1))
    assert ref>0
    return dict(scalar=float((variance+mean**2).mean()/n**2),random=float(ref),
                diagonal=float(np.sum((k/c-1)*v)/((d-1)*v.sum())),
                imbalance=float(np.mean(mean**2)/n**2),
                all_energy=float(v[c==k].sum()/v.sum()),
                all_rows=float((c==k).mean()))


def even(d,k=20):
    n=k//d
    t=k/d-n
    assert n and d>1
    return ((1.-t)*(k/n-1.)+t*(k/(n+1)-1.))/(d-1)


def analyze(a,b,d):
    s,e=energy(a,b)
    n=counts(e,d)
    x=exact(s,e,n,d)
    return [x['scalar']/x['random'],x['diagonal'],x['imbalance']/x['random'],x['all_energy'],x['all_rows'],
            (n>1).mean(),e[n>1].sum()/e.sum()]
