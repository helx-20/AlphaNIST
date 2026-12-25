"""Evaluate fixed-size fractional bands using the unbiased random part of the label tape."""
import numpy as np
from refit_head import PRICE

FRACTIONS = (.05,.10,.20)
MODELS = ('linear','residual','adapt')
CONTRASTS = ((1,0),(2,0),(2,1))
COLUMNS = ('mass','g','d','hits','empty','n','tie','pop_hits')


def share(score, fraction):
    assert score.ndim==1 and len(score)>=24 and np.isfinite(score).all() and 0<fraction<1
    n = len(score)
    t = fraction*n
    edge = n-int(np.ceil(t))
    cut = np.partition(score,edge)[edge]
    tied = score==cut
    a = (score>cut).astype(float)
    a[tied] = (t-a.sum()) / int(tied.sum())
    assert np.all((0<=a)&(a<=1)) and abs(a.sum()-t)<1.e-9
    return a, int(tied.sum())


def totals(score, g, d, fraction):
    # The first 24 entries are an unordered random sample. No dependence on the order in share().
    assert g.shape==d.shape==(24,) and np.isfinite(g).all() and (d>0).all()
    n=len(score)
    a,ties=share(score,fraction)
    hit=a[:24]
    h=hit*n/24
    return np.array([n*fraction, h@g, h@d, hit.sum(), float(not hit.any()), n, float(ties>1), h.sum()])


def net_step(x):
    mass,g,d = (x[...,j] for j in range(3))
    assert (mass>0).all() and (d>0).all()
    return np.stack(((g-PRICE*d)/mass,g/d),axis=-1)


def summarize(data):
    z = data.sum(0)
    pts=net_step(z)
    return {m:{str(f):dict(**dict(zip(COLUMNS,z[i,j].tolist(),strict=True)),
                              net=float(pts[i,j,0]), step=float(pts[i,j,1]))
               for j,f in enumerate(FRACTIONS)} for i,m in enumerate(MODELS[:len(z)])}


def interval(theta,rep,names):
    assert theta.ndim==1 and rep.shape==(10000,len(theta)) and len(names)==len(theta)
    assert np.isfinite(rep).all()
    delta=rep-theta
    se=rep.std(0,ddof=1)
    if np.any(se<=0.):
        return dict(degenerate=True)
    c=float(np.quantile(np.max(np.abs(delta/se),axis=1),.95))
    return dict(critical=c,items={name:dict(value=float(t),se=float(s),low=float(t-c*s),high=float(t+c*s),
                               single=np.quantile(r,[.025,.975]).tolist())
                               for name,t,s,r in zip(names,theta,se,rep.T,strict=True)})


def contrasts(points,baseline):
    if baseline:
        return points[...,0:1,:]
    return np.stack([points[...,a,:]-points[...,b,:] for a,b in CONTRASTS],axis=-2)


def report(rows,baseline=False):
    rng=np.random.default_rng(76251226)
    details={}
    estimates=[]
    names=[]
    m=1 if baseline else 3
    assert set(rows)=={(v,a) for v,ages in [(18,[8,16,24,32]),(12,[32,64,96,128]),(14,[32,64,96,128])] for a in ages}
    for phase,vs in [('early',(18,)),('late',(12,14))]:
        whole=[]
        each={}
        draws=np.zeros((10000,m,len(COLUMNS)))
        for v,a in sorted(rows):
            if v not in vs:
                continue
            z=np.asarray(rows[v,a])
            n=32 if v==18 else 16
            assert z.shape==(n,m,3,len(COLUMNS)) and np.isfinite(z).all()
            assert np.array_equal(z[:,:,:,5],np.broadcast_to(z[:,0:1,0:1,5],z.shape[:3]))
            ids=rng.integers(n,size=(10000,n))
            draws+=z[:,:,1,:][ids].sum(1)
            whole.append(z)
            each.setdefault(str(a),[]).append(z)
        x=np.concatenate(whole,axis=0)
        assert len(x)==128
        details[phase]=dict(all=summarize(x),by_age={a:summarize(np.concatenate(z,0)) for a,z in each.items()})
        joined=np.concatenate([x[:,:,1,:].sum(0,keepdims=True),draws],axis=0)
        estimates.append(contrasts(net_step(joined),baseline))
        names.extend([phase+'_linear'] if baseline else
                     [phase+'_'+MODELS[a]+'_minus_'+MODELS[b] for a,b in CONTRASTS])
    values=np.concatenate(estimates,axis=1)
    out={label:interval(values[0,:,j],values[1:,:,j],names) for j,label in enumerate(('net','step'))}
    return dict(summary=details,intervals=out)
