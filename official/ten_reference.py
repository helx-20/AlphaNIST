"""Two matched unsplit references for the boundary and score-control experiments."""
import numpy as np

SOURCES=('boundary','control')
LAWS=('risk','uniform')
AXES=('raw','adam')
SEED=7625401
N=10000
KEYS={'boundary':('A/N','B/N','E/N'),
      'control':('N0/N','N1/N','B0/N','B1/N','B/N','B0/B','B1/B','interaction')}
WIDTH={'boundary':23,'control':49}
EXTRA={'boundary':5,'control':7}


def project(t,g,v,risk,flat):
    """Single birth cohort, two scales. v is the control-corrected moment or None."""
    assert t.ndim==1 and g.shape==(len(t),2) and (t>0).all()
    assert len(t) and (t<=350).all() and np.isfinite(g).all()
    out=[]
    bounds=[]
    for u in [risk,flat]:
        assert u.shape==t.shape and np.isfinite(u).all() and (u>0.).all()
        a=[[u@t],(g/u[:,None]).sum(0)]
        if v is not None:
            assert v.shape==g.shape and np.isfinite(v).all()
            a.append((v/u[:,None]).sum(0))
        a.append([u.sum(),u@u])
        out.append(np.concatenate(a))
        bounds.append((u.min(),u.max()))
    return np.concatenate(out),np.asarray(bounds)


def values(src,x):
    p,n=WIDTH[src],EXTRA[src]
    assert x.ndim==2 and x.shape[1]==p+n*2 and np.isfinite(x).all()
    a=x[:,:p]
    m=x[:,p:].reshape(len(x),2,n)
    # Uniform (second law) is also a control sum stored in the original report.
    np.testing.assert_allclose(m[:,1,:3],a[:,4:7],atol=2.e-7,rtol=1.e-11)
    r=a[:,0:1]
    k=a[:,7:8]
    assert (r>0).all() and (k>0).all() and (m[:,:,0]>0).all()
    c=a[:,1:2]/r
    z=a[:,2:4]/r
    base=c*z
    assert (c>0).all() and (base>0).all()
    ref=m[:,:,:1]*m[:,:,1:3]/np.square(r[:,None,:])
    assert (ref>0).all()
    def check(*ys):
        for y in ys:
            assert np.isfinite(y).all() and (y>0.).all()
    if src=='boundary':
        only=a[:,8:11]/k
        low=a[:,11:14]/r
        full=a[:,17:20]/k
        L=(c+only[:,:1])*(z-only[:,1:])
        E=(c-low[:,:1]+full[:,:1])*(z+low[:,1:]-full[:,1:])
        check(L,E)
        data=dict(A=base,B=L,E=E)
        d=np.stack([v[:,None,:]/ref-1. for v in data.values()],2)
        np.testing.assert_allclose((1.+d[:,:,2])/(1.+d[:,:,0]),np.repeat((E/base)[:,None,:],2,1),
                                   atol=1.e-12,rtol=1.e-11)
    else:
        def both(y):
            h=y.reshape(-1,2,3,3)
            np.testing.assert_allclose(h,h.swapaxes(-2,-1),rtol=1.e-12,atol=1.e-10)
            return h[:,:,0,0],h[:,:,0,0]+h[:,:,2,2]-2.*h[:,:,0,2]
        x0,t0=both(a[:,8:26])
        gain,tg=both(a[:,27:45])
        np.testing.assert_allclose(x0/r,z,atol=1.e-10,rtol=1.e-11)
        C=c+a[:,26:27]/k
        N1=C*(z-gain/k)
        B0=c*t0/r
        B1=C*(t0/r-tg/k)
        alt=m[:,:,:1]*m[:,:,3:5]/np.square(r[:,None,:])
        check(alt,N1,B0,B1)
        data=dict(N0=base,N1=N1,B0=B0,B1=B1)
        moves=[v[:,None,:]/ref-1. for v in data.values()]
        moves.extend([alt/ref-1.,B0[:,None,:]/alt-1.,B1[:,None,:]/alt-1.])
        moves.append((B0[:,None,:]-alt-base[:,None,:]+ref)/ref)
        d=np.stack(moves,2)
        np.testing.assert_allclose(d[:,:,7],d[:,:,2]-d[:,:,4]-d[:,:,0],atol=1.e-12)
        for j in range(2):
            np.testing.assert_allclose(1.+d[:,:,2+j],(1.+d[:,:,5+j])*(1.+d[:,:,4]),atol=1.e-12)
        data['reference_B']=alt
    data['reference_N']=ref
    assert d.shape==(len(x),2,len(KEYS[src]),2) and np.isfinite(d).all()
    return d,data


def interval(mean,se,k):
    out={}
    for axis,v,s in zip(AXES,mean,se,strict=True):
        limits=None if s<=1.e-14 else [float(v-k*s),float(v+k*s)]
        out[axis]=dict(value=float(v),se=float(s),joint=limits)
    l,r=[out[a]['joint'] for a in AXES]
    state='undefined' if l is None or r is None else (
        'lower' if l[1]<0. and r[0]<=0. else ('higher' if l[0]>0. and r[1]>=0. else 'unresolved'))
    return dict(**out,state=state)


def summarize(rows,formal=True):
    rng=np.random.default_rng(SEED)
    output={}
    means=[]
    devs=[]
    for src in SOURCES:
        y=rows[src]
        n=192 if formal else 4
        assert len(y)==n
        x=np.asarray(y,dtype=float)
        total=x.sum(0,keepdims=True)
        d,j=values(src,total)
        ref=total[0,0]
        extra=total[0,WIDTH[src]:].reshape(2,-1)
        stats={}
        for name,z in zip(LAWS,extra,strict=True):
            ess=float(z[-2]**2/z[-1])
            assert 0.<ess<=ref*(1.+1.e-10)
            stats[name]=dict(mean=float(z[-2]/ref),ess=ess)
        output[src]=dict(reference=int(ref),births=int(total[0,7]),transport=stats,
                         costs={k:v[0].tolist() for k,v in j.items()})
        if not formal:
            continue
        reps=np.zeros((N,x.shape[1]))
        for phase in np.split(x,2):
            reps+=rng.multinomial(96,np.full(96,1./96),size=N)@phase
        means.append(d[0].reshape(-1,2))
        devs.append((values(src,reps)[0]-d).reshape(N,-1,2))
    if not formal:
        return output,None
    mean=np.concatenate(means)
    delta=np.concatenate(devs,axis=1)
    assert mean.shape==(22,2) and delta.shape==(N,22,2)
    se=delta.std(0,ddof=1)
    active=se>1.e-14
    assert active.any() and np.isfinite(se).all()
    k=float(np.quantile(np.abs(delta[:,active]/se[active]).max(1),.95))
    assert np.isfinite(k) and k>0
    labels=[f'{s}.{r}.{e}' for s in SOURCES for r in LAWS for e in KEYS[s]]
    tests={key:interval(m,s,k) for key,m,s in zip(labels,mean,se,strict=True)}
    return output,dict(family=44,defined=int(active.sum()),critical=k,seed=SEED,draws=N,tests=tests)
