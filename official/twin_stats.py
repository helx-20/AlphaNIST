"""Fit box-constrained paired baselines once, then evaluate only on two untouched segments."""
from itertools import product
import numpy as np

SEED=7625136
TAGS=('plain','first','joint','first_minus_plain','joint_minus_plain','joint_minus_first')
SCALES=('raw','adam')


def solve(m,b):
    m,b=np.asarray(m,float),np.asarray(b,float)
    k=len(b)
    assert m.shape==(k,k) and k in (1,3) and np.isfinite(m).all() and np.isfinite(b).all()
    assert np.array_equal(m,m.T) and np.trace(m)>0.
    ridge=1.e-8*np.trace(m)
    a=m+ridge*np.eye(k)
    assert np.linalg.eigvalsh(a).min()>0.
    best=None
    for face in product((-1,0,1),repeat=k):
        beta=np.asarray(face,float)
        free=beta==0.
        if free.any():
            beta[free]=np.linalg.solve(a[np.ix_(free,free)],(b-a@beta)[free])
        if np.abs(beta).max()>1.+1.e-12:
            continue
        beta=beta.clip(-1,1)
        val=beta@a@beta-2*beta@b
        if best is None or val<best[0]:
            best=(val,beta)
    obj,beta=best
    # Projected gradient optimality is independent of which face was enumerated first.
    grad=a@beta-b
    np.testing.assert_allclose(beta,(beta-grad/np.trace(a)).clip(-1,1),rtol=0,atol=1.e-9)
    return beta,dict(ridge=float(ridge),objective=float(obj),gradient=grad.tolist())


def fit(x):
    assert x.shape==(96,40) and np.isfinite(x).all()
    s=x.sum(0)
    assert s[4]>0.
    g=s[8:].reshape(2,4,4)[0]/s[4]
    beta=np.zeros((3,3))
    logs=[]
    for row,n in ((1,1),(2,3)):
        z,log=solve(g[1:n+1,1:n+1],g[0,1:n+1])
        beta[row,:n]=z
        logs.append(log)
    return beta,dict(beta=beta.tolist(),gram=g.tolist(),checks=logs)


def values(x,beta):
    # Layout: number, C, raw V, rescaled V, number of eligible births, D, both gains, 2 x 4 x 4 sums.
    assert x.ndim==2 and x.shape[1]==40 and beta.shape==(3,3) and np.isfinite(x).all()
    assert (x[:,[0,1,2,3,4]]>0.).all() and (x[:,5]>=0.).all()
    c=x[:,1:2]/x[:,0:1]
    v=x[:,2:4]/x[:,0:1]
    d=x[:,5:6]/x[:,4:5]
    gain=x[:,6:8]/x[:,4:5]
    g=(x[:,8:]/x[:,4:5]).reshape(len(x),2,4,4)
    assert np.array_equal(g,g.swapaxes(2,3))
    m,b=g[:,:,1:,1:],g[:,:,0,1:]
    linear=-2*np.einsum('bki,ri->bkr',b,beta)
    quadratic=np.einsum('ri,bkij,rj->bkr',beta,m,beta)
    corrected=(linear+quadratic)*(c+d)[:,:,None]/(c*v)[:,:,None]
    base=(v*d-(c+d)*gain)/(c*v)
    total=base[:,:,None]+corrected
    out=np.concatenate((total,corrected[:,:,1:],(corrected[:,:,2]-corrected[:,:,1])[:,:,None]),2)
    assert np.isfinite(out).all() and np.array_equal(base,out[:,:,0])
    np.testing.assert_allclose(out[:,:,4]-out[:,:,3],out[:,:,5],rtol=1.e-10,atol=1.e-15)
    return out,dict(refs=int(x[0,0]),births=int(x[0,4]),cost=float(c[0,0]),variance=v[0].tolist(),
                    extra=float(d[0,0]),gain=gain[0].tolist(),gram=g[0].tolist(),
                    linear=linear[0].tolist(),quadratic=quadratic[0].tolist())


def infer(measure,matrices,reps=10000):
    assert measure.shape==(288,17) and matrices.shape==(288,2,4,4)
    assert (measure[:,[0,4]]>=0).all()
    assert np.array_equal(matrices,matrices.swapaxes(2,3))
    x=np.concatenate((measure[:,:8],matrices.reshape(288,-1)),axis=1)
    beta,training=fit(x[:96])
    # Summarize two untouched segments using the same random indices for all columns.
    # A matrix multiply can round duplicated columns differently on the CPU. Resample each
    # unique symmetric entry once and reconstruct its exact copy, never repair asymmetric inputs.
    i,j=np.triu_indices(4)
    active=np.r_[np.arange(8),8+4*i+j,24+4*i+j]
    y=x[96:,active].reshape(2,96,-1)
    rng=np.random.default_rng(SEED)
    totals=[y.sum((0,1))[None]]
    for start in range(0,reps,250):
        w=rng.multinomial(96,np.full(96,1/96.),size=(min(250,reps-start),2))
        totals.append(np.einsum('bji,jik->bk',w.astype(float),y,optimize=True))
    packet=np.concatenate(totals)
    gram=np.empty((len(packet),2,4,4))
    gram[:,:,i,j]=gram[:,:,j,i]=packet[:,8:].reshape(-1,2,len(i))
    z,held=values(np.concatenate([packet[:,:8],gram.reshape(len(packet),32)],1),beta)
    out=dict(fit=training,held=held,seed=SEED,reps=reps,family=len(TAGS),scales={})
    for k,metric in enumerate(SCALES):
        q=z[:,k]
        se=q[1:].std(0,ddof=1)
        keep=np.ones(len(TAGS),bool)
        if beta[1,0]==0.:
            assert not q[:,3].any()
            keep[3]=False
        assert (se[keep]>1.e-14).all()
        score=np.abs((q[1:,keep]-q[0,keep])/se[keep])
        cut=float(np.quantile(score.max(1),.95))
        assert 0.<cut<np.inf
        result={}
        for j,name in enumerate(TAGS):
            val=float(q[0,j])
            result[name]=dict(value=val,se=float(se[j]),joint=[val-cut*se[j],val+cut*se[j]])
        out['scales'][metric]=dict(critical=cut,details=result)
    def useful(key):
        a,b=[out['scales'][m]['details'][key]['joint'] for m in SCALES]
        return bool(a[1]<0. and b[0]<=0.)
    out['both']=all(useful(tag) for tag in TAGS[-2:])
    return out
