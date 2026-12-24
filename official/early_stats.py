"""Early split study. The release rule uses only three raw full-gradient comparisons."""
import numpy as np
from early_choice import AGES,RULES
from early_evidence import CREDIT
from cycle_rule import POP

SEED=768182
REPS=10000
# Each arm contributes d, 4 raw, 4 Adam, 3 binary columns.
WIDTH=4+12*len(RULES)
METRICS=('raw','suffix','adam','adam_suffix','binary','residual')
CROSS=('price_minus_ratio','binary_minus_ratio','unweighted_minus_binary','ratio_minus_random')
PAIRS=((2,1),(3,1),(4,3),(1,0))
LABELS=RULES+CROSS


def vector(q):
    matrix=np.column_stack((q['d'],q['g'].reshape(len(q['d']),8),q['b']))
    assert matrix.shape==(len(q['d']),12) and q['use'].shape==(len(matrix),len(RULES))
    x=np.r_[q['base'],(q['use'].T@matrix).ravel()/POP]
    assert x.shape==(WIDTH,) and np.isfinite(x).all()
    return x


def estimate(x):
    assert x.shape[-1]==WIDTH and np.isfinite(x).all()
    data=x[...,4:].reshape(*x.shape[:-1],len(RULES),12)
    c=x[...,:1,None]
    v=x[...,[1,1,2,2,3,3],None]
    d=data[...,None,:,0]
    g=data[...,[1,2,5,6,9,11]].swapaxes(-1,-2)
    assert (c>0).all() and (d>=0).all()
    num=v*d-(c+d)*g
    gaps=np.stack([num[...,i]-num[...,j] for i,j in PAIRS],axis=-1)
    denom=c*v
    return denom[...,0],np.concatenate((num,gaps),-1)


def resample(data,reps,seed):
    # One double-rank block is the unit. A full run supplies 32 units for each age.
    assert data.shape==(4,4,32,WIDTH)
    rng=np.random.default_rng(seed)
    mean=data.mean((0,2))
    # Keep equal collection-run weights in every bootstrap draw.
    pieces=[mean[None]]
    for k in range(0,reps,500):
        count=min(reps-k,500)
        w=rng.multinomial(32,[1/32]*32,size=(count,4,4))
        pieces.append(np.einsum('bhan,hanx->bax',w.astype(float),data,optimize=True)/128.)
    return np.concatenate(pieces)


def deletion(data):
    # Delete each block within its own collection run. Recompute that run's mean.
    assert data.shape==(4,4,32,WIDTH)
    avg=data.mean((0,2))
    y=avg[None,:,None,:]+(data.mean(2,keepdims=True)-data)/(4*31)
    return y.transpose(0,2,1,3).reshape(128,4,WIDTH)


def analyze(data,reps=REPS,seed=SEED):
    a=resample(data,reps,seed)
    loo=deletion(data)
    den,num=estimate(a)
    ld,ln=estimate(loo)
    assert num.shape==(reps+1,4,len(METRICS),len(LABELS))
    detail={}
    primary=[]
    for i,t in enumerate(AGES):
        items=detail[str(t)]={}
        for j,m in enumerate(METRICS):
            q=items[m]={}
            for k,name in enumerate(LABELS):
                base=den[:,i,j]
                val=num[:,i,j,k]
                missing=int((base[1:]<=0.).sum())
                r=q[name]=dict(numerator=float(val[0]),denominator=float(base[0]),
                               invalid=missing,defined=False)
                if base[0]<=0.:
                    continue
                p=r['value']=float(val[0]/base[0])
                if ld[:,i,j].min()>0.:
                    v=ln[:,i,j,k]/ld[:,i,j]
                    r['deletion']=[float(v.min()),float(v.max())]
                if missing:
                    continue
                z=val[1:]/base[1:]
                s=float(z.std(ddof=1))
                if not np.isfinite(z).all() or s<=1.e-14:
                    continue
                r.update(defined=True,se=s,single=np.percentile(z,[2.5,97.5]).tolist())
                if i<3 and m=='raw' and name=='ratio':
                    primary.append(np.abs(z-p)/s)
    approved=[]
    mult=None
    if len(primary)==3:
        mult=float(np.percentile(np.maximum.reduce(primary),95))
        for t in AGES[:3]:
            row=detail[str(t)]['raw']['ratio']
            half=mult*row['se']
            row['joint']=[row['value']-half,row['value']+half]
            if row['joint'][1]<0.:
                approved.append(t)
    return dict(means=a[0].tolist(),seed=seed,reps=reps,primary=list(AGES[:3]),critical=mult,
                approved=approved if mult is not None else None,estimates=detail)


def aggregate(d,mask):
    assert mask.dtype==bool and mask.shape==d['w'].shape
    def sumv(x):
        return x[mask].sum(0)
    failures=(d['y'][mask]!=0).sum(-1)
    g=sumv(d['g'])
    step=float(sumv(d['d']))
    risk=sumv(d['p'])
    actual=[int((d['y'][mask]==i).sum()) for i in (1,2)]
    n=int(mask.sum())
    b=sumv(d['b'])
    assert abs(b[0]+b[1]-b[2])<1.e-8
    assert sum(actual)==failures.sum()
    return dict(n=n,d=step,weight=float(sumv(d['w'])),weight2=float(sumv(d['w']**2)),
                predicted_time=float(sumv(d['pred'][:,1])),predicted_gain=float(sumv(d['w']**2*d['pred'][:,0])),
                raw=g[0].tolist(),adam=g[1].tolist(),binary=b.tolist(),
                by_failed=np.bincount(failures,minlength=3).tolist(),risk=risk.tolist(),actual=actual)


def cohort(parts):
    z={k:np.concatenate([r[k] for r in parts]) for k in parts[0] if k!='base'}
    base=np.stack([r['base'] for r in parts]).mean(0)
    shape=len(parts)*POP
    def table(mask):
        return dict(**aggregate(z,mask),tasks=[aggregate(z,mask&(z['task']==k)) for k in range(5)],
                    outcomes=[aggregate(z,mask&((z['y']!=0).sum(-1)==n)) for n in range(3)])
    totals={m:table(z['use'][:,i]) for i,m in enumerate(RULES)}
    overlap=(z['use'].astype(int).T@z['use'].astype(int)).tolist()
    raw=np.stack([vector(r) for r in parts]).mean(0)
    np.testing.assert_allclose(base,raw[:4])
    for j,m in enumerate(RULES):
        v=totals[m]
        assert sum(v['by_failed'])==v['n']==sum(p['n'] for p in v['tasks'])==overlap[j][j]
        direct=np.r_[v['d'],v['raw'],v['adam'],v['binary']]
        np.testing.assert_allclose(direct/shape,raw[4+12*j:16+12*j],rtol=1.e-9,atol=1.e-9)
    by=[]
    for i in range(5):
        mask=z['ref_task']==i
        by.append(dict(n=int(mask.sum()),d=int(z['ref_d'][mask].sum()),weight=float(z['ref_w'][mask].sum()),
                       outcome=np.bincount(z['ref_y'][mask],minlength=3).tolist()))
    return dict(base=base.tolist(),openings=shape,union=len(z['w']),reference=by,overlap=overlap,rules=totals)
