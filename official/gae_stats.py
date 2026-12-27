"""Compare fixed-estimator noise and off-diagonal mean signals from paired two-GPU blocks."""
import numpy as np
from variance_stats import simultaneous
from stream_evidence import METRICS

SEED=95261229
STEPS=4096*2*32
LAM=(.9,.5,0.)
NAMES=('half','zero')
FIELDS=('change','b','c','shift','along','D','Q','mse')
KEYS=('a',)+tuple(f'{n}_{key}' for n in NAMES for key in FIELDS)
QPAIRS=((0,0),(0,1),(1,1),(0,2),(2,2))


def pack(gram):
    """Store paired sums for i<j only. No diagonal, even under repeated resampling."""
    n=gram.shape[-1]
    assert gram.shape==(2,3,n,3,n) and n>=2
    assert np.isfinite(gram).all()
    np.testing.assert_allclose(gram,gram.transpose(0,3,4,1,2),rtol=1.e-10,atol=1.e-9)
    i,j=np.triu_indices(n,1)
    cuts=[]
    for u,v in QPAIRS:
        g=gram[:,u,:,v,:]
        cuts.append(g[:,i,j]+g[:,j,i])
    return np.stack(cuts,2)


def values(vectors,counts,cross):
    """vectors has the bootstrap step/count totals. cross is the normalized vector product per opening."""
    assert vectors.ndim==2 and vectors.shape[1]==8
    assert cross.shape==(len(vectors),2,5) and counts.shape==(len(vectors),)
    assert (counts>0.).all() and np.isfinite(cross).all()
    assert np.isfinite(vectors).all() and (vectors>0.).all()
    cost=vectors[:,1]/vectors[:,0]
    v=vectors[:,2:].reshape(-1,2,3)/vectors[:,None,:1]
    norm=STEPS/(cost[:,None]*v[:,:,0])
    k=cross/counts[:,None,None]*norm[:,:,None]
    a=k[:,:,0]
    terms=[a]
    for j in range(2):
        b,c=k[:,:,1+2*j],k[:,:,2+2*j]
        r=v[:,:,j+1]/v[:,:,0]
        shift=c+a-2*b
        terms.extend([r-1.,b,c,shift,b-a,r*a*a-.5*b*b,a*c-b*b,r-1.+shift])
    z=np.stack(terms,axis=-1)
    assert z.shape==(len(vectors),2,len(KEYS)) and np.isfinite(z).all()
    return z,v


def weighted(rows,pairs,w):
    n=len(rows)
    i,j=np.triu_indices(n,1)
    assert pairs.shape==(2,len(i),5) and rows.shape==(n,8)
    assert w.ndim==2 and w.shape[1]==n and (w>=0).all()
    use=w[:,i]*w[:,j]
    y=np.column_stack((2.*rows[i,0]*rows[j,0],pairs.transpose(1,0,2).reshape(len(i),10)))
    r=use@y
    return values(w@rows,r[:,0],r[:,1:].reshape(-1,2,5))


def decision(s,n):
    def field(k):
        return s[n+'_'+k]
    a,b,d,q=s['a'],field('b'),field('D'),field('Q')
    if min(a['lower'],b['lower'])<=0.:
        return dict(eligible=False)
    y,t=a['value'],b['value']
    r=field('change')['value']+1.
    same=r*(y/t)**2
    tilt=q['value']/t**2
    total=same+y*tilt
    top=d['upper']+max(a[k]*q[v] for k in ('lower','upper') for v in ('lower','upper'))
    np.testing.assert_allclose(total,.5+(d['value']+y*q['value'])/t**2,atol=1.e-12)
    return dict(eligible=True,strength=t/y,matched=same,orthogonal=tilt,mse_ratio=total,
                matched_halved=d['upper']<0.,mse_boundary=top,mse_halved=top<0.)


def inference(rows,pairs,reps=10000):
    assert rows.shape==(192,8) and pairs.shape==(2,192*191//2,5)
    assert (rows[:,:2]>0).all() and (rows[:,:2]==np.rint(rows[:,:2])).all()
    assert np.isfinite(rows).all() and np.isfinite(pairs).all()
    rng=np.random.default_rng(SEED)
    point,variances=weighted(rows,pairs,np.ones((1,len(rows))))
    samples=[point]
    for start in range(0,reps,125):
        count=min(125,reps-start)
        freq=rng.multinomial(96,np.full(96,1./96.),size=(count,2)).reshape(count,192)
        samples.append(weighted(rows,pairs,freq.astype(float))[0])
    out=simultaneous(np.concatenate(samples),KEYS,SEED)
    assert out['family']==34
    out.update(reference=int(rows[:,0].sum()),steps=int(rows[:,1].sum()),variance=variances[0].tolist(),
               interpretation={m:{n:decision(out['scales'][m],n) for n in NAMES} for m in METRICS})
    return out
