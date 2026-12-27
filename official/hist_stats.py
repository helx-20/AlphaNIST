"""Pair differences estimate variance. Products of different batches estimate mean alignment."""
import numpy as np
from variance_stats import simultaneous

SEED=95261230
WINDOWS=8
ARMS=('moment','history')
FIELDS=('b','c','b_minus_a','p','R','mse','Q','D','D_bias')
KEYS=('a',)+tuple(t+'_'+k for t in ARMS for k in FIELDS)


def packed(gram):
    n=gram.shape[-1]
    assert gram.shape==(2,5,n,n) and n>=2 and np.isfinite(gram).all()
    for j in (0,2,4):
        q=gram[:,j]
        np.testing.assert_allclose(q,q.swapaxes(1,2),rtol=1.e-11,atol=1.e-10)
    i,j=np.triu_indices(n,1)
    h=.5*(gram+gram.swapaxes(2,3))
    sig=h[:,:,i,j]
    diag=np.diagonal(h,axis1=-2,axis2=-1)
    v=.5*(diag[:,:,i]+diag[:,:,j])-sig
    assert np.min(v[:,::2,:])>=-1.e-12*max(1.,np.abs(diag).max())
    return np.concatenate((sig,v[:,::2,:]),axis=1).transpose(2,0,1).copy()


def values(s):
    assert s.ndim==3 and s.shape[1:]==(2,8) and np.isfinite(s).all()
    assert (s[:,:,5:]>0).all()
    v=s[:,:,5]
    a=WINDOWS*s[:,:,0]/v
    parts=[a]
    for i in range(2):
        b=WINDOWS*s[:,:,1+2*i]/v
        c=WINDOWS*s[:,:,2+2*i]/v
        p=c+a-2*b
        r=s[:,:,6+i]/v
        q=a*c-b*b
        d=r*a*a-.5*b*b
        parts.extend([b,c,b-a,p,r,r+p,q,d,d+a*q])
    y=np.stack(parts,axis=-1)
    assert y.shape==(len(s),2,len(KEYS)) and np.isfinite(y).all()
    return y


def weighted(pair,w):
    n=w.shape[1]
    i,j=np.triu_indices(n,1)
    assert pair.shape==(len(i),2,8) and w.ndim==2 and (w>=0.).all()
    counts=w[:,i]*w[:,j]
    assert (counts.sum(1)>0.).all()
    # Common pair count cancels from each ratio.
    return values((counts@pair.reshape(len(i),-1)).reshape(-1,2,8))


def decision(z,arm):
    a=z['a']
    def get(k):
        return z[arm+'_'+k]
    b=get('b')
    enough=min(a['lower'],b['lower'])>0.
    var=get('R')['upper']<.5
    mse=get('mse')['upper']<.5
    mv=enough and get('D')['upper']<0.
    me=mv and get('D_bias')['upper']<0.
    out=dict(fixed_half=var,fixed_both=var and mse,matched_variance=mv,
             matched_both=me,all_pass=me and var and mse,identified=enough)
    if enough:
        s,t=a['value'],b['value']
        r=get('R')['value']*(s/t)**2
        out.update(alignment=t/s,matched_R=r,matched_mse=r+s*get('Q')['value']/t**2)
    return out


def analyze(pair,reps=10000):
    assert pair.shape==(192*191//2,2,8) and np.isfinite(pair).all()
    base=weighted(pair,np.ones((1,192)))
    rng=np.random.default_rng(SEED)
    rows=[base]
    for i in range(0,reps,96):
        w=rng.multinomial(96,np.full(96,1./96),size=(min(reps-i,96),2)).reshape(-1,192)
        rows.append(weighted(pair,w.astype(float)))
    d=simultaneous(np.concatenate(rows),KEYS,SEED)
    d['decision']={m:{t:decision(z,t) for t in ARMS} for m,z in d['scales'].items()}
    assert d['family']==38
    return d
