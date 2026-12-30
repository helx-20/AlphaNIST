"""Out-of-sample fixed-start and fixed-step contrasts on two nonoverlapping held-out sets."""
import numpy as np
from repeat_law import law

CODES=('current','uniform','slot','R','X','T','G','pureT','pureX','pureG')
PAIRS=(('R','current'),('X','R'),('T','X'),('G','T'),('G','X'),
       ('G','current'),('G','uniform'),('G','slot'),('pureG','pureT'),('pureG','pureX'))
COLS=('raw','adam','raw_step','adam_step')
SEED=112723
REPS=10000


def batch_sums(data,tables):
    s,t,v,b=data
    n=len(tables['current'])
    assert len(s)==len(b) and s.min()>=0 and s.max()<n and (t>0).all()
    assert np.array_equal(np.unique(b),np.arange(288))
    assert np.isfinite(v).all() and v.shape==(len(b),2)
    counts=np.bincount(b)
    vals=[counts]
    for k in CODES:
        u=law(tables[k])[s]/tables['current'][s]
        vals.extend(np.bincount(b,weights=h) for h in (t*u,v[:,0]/u,v[:,1]/u))
    return np.stack(vals,axis=1)


def moments(z):
    z=np.atleast_2d(z)
    assert z.shape[1]==1+3*len(CODES) and (z[:,0]>0).all() and np.isfinite(z).all()
    x=(z[:,1:]/z[:,:1]).reshape(len(z),len(CODES),3)
    assert x.min()>0
    return x,np.concatenate((x[:,:,1:],x[:,:,:1]*x[:,:,1:]),axis=-1)


def delta(z):
    x,y=moments(z)
    return np.stack([y[:,CODES.index(a)]/y[:,CODES.index(b)]-1 for a,b in PAIRS],1)


def bootstrap(x,rng):
    assert x.shape==(288,31)
    v=np.zeros((REPS,x.shape[1]))
    for a in np.split(x,3):
        v+=rng.multinomial(96,np.full(96,1/96),size=REPS)@a
    return v


def compare(batches,duplicates):
    assert len(batches)==2
    rng=np.random.default_rng(SEED)
    obs=np.concatenate([delta(x.sum(0)) for x in batches])
    rep=np.stack([delta(bootstrap(x,rng)) for x in batches],1)
    assert rep.shape==(REPS,2,10,4)
    se=rep.std(0,ddof=1)
    active=se>1.e-13
    assert np.array_equal(active,np.broadcast_to(~np.asarray(duplicates)[None,:,None],obs.shape))
    assert np.all(obs[~active]==0)
    std=np.abs(rep-obs)/np.where(active,se,np.inf)
    q=float(np.quantile(std.max((1,2,3)),.95))
    coef={}
    for h,src in enumerate(('mirror','loan')):
        row={}
        for j,(l,r) in enumerate(PAIRS):
            row[l+'_'+r]={k:dict(mean=u,se=e,ci=[u-q*e,u+q*e],
                 fixed=bool(not active[h,j,i]))
                 for i,(k,u,e) in enumerate(zip(COLS,obs[h,j],se[h,j],strict=True))}
        coef[src]=row
    keep=all(x['G_T']['raw']['ci'][1]<0 and x['G_T']['adam']['ci'][0]<=0 for x in coef.values())
    ahead=all(x['G_X']['raw']['ci'][1]<0 for x in coef.values())
    return dict(family=int(obs.size),active=int(active.sum()),reps=REPS,seed=SEED,
                critical=q,contrasts=coef,passes=bool(keep),beats_frame=bool(ahead))
