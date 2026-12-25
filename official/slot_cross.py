"""Cross the two reference panels at an original slot, not at the episode or task level."""
from pathlib import Path
import json,sys
import numpy as np
from scipy.sparse import csr_matrix
from slot_data import Data,TAGS

PIN='402c7f6a20c988c68421d2b59e6190c7a3f5f1a9dfb35909aa78d95a99873e49'
REPS=2000
SEED=8025121


def weights(rng,n=288,reps=REPS):
    assert n%3==0
    k=n//3
    return np.hstack([rng.multinomial(k,np.full(k,1./k),size=reps) for _ in range(3)]).astype(float)


def means(z,q,base):
    u=base[z['slot']]/q[z['slot']]
    return np.r_[np.mean(z['steps']*u),np.mean(z['values']/u[:,None],axis=0)]


def residual(z,q,base,scale):
    u=base[z['slot']]/q[z['slot']]
    return z['values']/(u[:,None]*scale[None,1:])-(u*z['steps']/scale[0])[:,None]


def panels(s,x,base,k):
    v=csr_matrix((x,(s['block'],s['slot'])),shape=(k,len(base)))
    assert v.shape==(k,len(base))
    return v


def pair(a,b,p):
    """Matrix of all block pairs. Form the bin product before normalizing by the sample counts."""
    assert p.ndim==1 and np.isfinite(p).all() and (p>0).all()
    assert a.shape==b.shape and a.shape[1]==len(p)
    raw=(a.multiply(1./p)@b.T).toarray()
    total=np.outer(a.sum(axis=1).A1,b.sum(axis=1).A1)/p.sum()
    x=a.sum(axis=0).A1
    y=b.sum(axis=0).A1
    term=x*y/p
    within=(x-p*x.sum()/p.sum())*(y-p*y.sum()/p.sum())/p
    m=raw-total
    scale=max(1.,abs(term).sum(),abs(within).sum())
    np.testing.assert_allclose(m.sum(),within.sum(),rtol=1.e-10,atol=1.e-11*scale)
    return m,term,within


def summarize(v,w1,w2,n):
    denom=(w1@n[0])*(w2@n[1])
    assert min(denom)>0
    se=((w1@v)*w2).sum(axis=1)/denom
    est=v.sum()/n[0].sum()/n[1].sum()
    return dict(point=float(est),draw_sd=float(se.std(ddof=1)),
                spread=np.quantile(se,[.025,.5,.975]).tolist())


def influence(term,denom):
    a=abs(term)
    assert np.isfinite(a).all() and denom>0
    return dict(sum=float(term.sum()/denom),positive=int((term>0).sum()),negative=int((term<0).sum()),
                maximum=float(a.max()/denom),signed_max=float(term[a.argmax()]/denom),
                share=float(a.max()/a.sum()) if a.sum() else None)


def assess(z,q,base,bin_id,scale,reps=REPS,seed=SEED,k=288):
    assert len(z)==2 and np.isfinite(scale).all() and min(scale)>0
    rng=np.random.default_rng(seed)
    w=[weights(rng,k,reps) for _ in range(2)]
    n=[np.bincount(s['block'],minlength=k) for s in z]
    denom=int(n[0].sum())*int(n[1].sum())
    x=[residual(s,q,base,scale) for s in z]
    hits=[np.bincount(s['slot'],minlength=len(q)) for s in z]
    out={}
    for j,key in enumerate(('raw','adam')):
        A,B=[panels(s,v[:,j],base,k) for s,v in zip(z,x,strict=True)]
        rows=[]
        total=np.zeros((k,k))
        free=np.zeros((k,k))
        signed=[]
        for group in np.unique(bin_id):
            mask=bin_id==group
            p=base[mask]
            assert abs(p.max()-p.min())<1.e-14
            u,v=hits[0][mask],hits[1][mask]
            m,t,e=pair(A[:,mask],B[:,mask],p)
            row=summarize(m,*w,n)
            bound=bool(p.mean()<=.5/len(q)+1.e-15)
            row.update(size=int(mask.sum()),mass=float(p.sum()),floor=bound,
                       roots=[int(u.sum()),int(v.sum())],both=int(((u>0)&(v>0)).sum()),
                       missed=int(((u==0)&(v==0)).sum()),pairs=int(u@v),
                       matched=influence(t,denom),adjusted=influence(e,denom))
            total+=m
            if not bound:
                free+=m
            signed.append(e)
            rows.append(row)
        out[key]=dict(all=summarize(total,*w,n),free=summarize(free,*w,n),
                      influence=influence(np.concatenate(signed),denom),bins=rows)
        np.testing.assert_allclose(out[key]['all']['point'],out[key]['influence']['sum'],atol=1.e-11)
    return out


def run(work):
    data=Data(work,PIN)
    q,base=data.q,data.base
    fit=data.sample('fit')
    scale=means(fit,q,base)
    pairs=[data.sample(s) for s in TAGS[1:]]
    np.testing.assert_allclose(residual(fit,q,base,scale).mean(0),[0.,0.],atol=2.e-11)
    obj=data.gate['model']['solution']
    np.testing.assert_allclose(scale[:2],[obj['cost'],obj['moment']],rtol=1.e-10)
    return dict(source=PIN,reps=REPS,seed=SEED,scale=scale.tolist(),sizes=data.meta['sizes'],
                axes=assess(pairs,q,base,data.bin,scale))


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,indent=1))
