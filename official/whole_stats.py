"""Full-batch trace covariance with paired, card-stratified resampling."""
import numpy as np

ARMS=('duration','head','weighted')
COLUMNS=('control','original','fixed','updated')
PAIRS=(('updated','original'),('fixed','original'),('updated','fixed'),
       ('original','control'),('updated','control'))
STAT=('variance','shift','error')
SEED=765813
REPS=10000


def draw(n,reps,seed=SEED):
    assert n>=2 and reps>=1
    rng=np.random.default_rng(seed)
    w=rng.multinomial(n,[1/n]*n,size=(2,reps)).astype(float)
    return np.concatenate((np.ones((2,1,n)),w),axis=1)


def evaluate(mats,w,averages=True):
    """Each layer's sample variance, U-statistic, and empirical functionals."""
    assert mats.ndim==3 and mats.shape[0]==w.shape[0]==2
    n=w.shape[2]
    assert mats.shape==(2,n,n) and n>=2 and np.isfinite(mats).all()
    assert (w[:,0]==1).all() and (w>=0).all() and (w.sum(-1)==n).all()
    diag=mats.diagonal(axis1=1,axis2=2)
    dot=np.einsum('ij,ikj->ik',diag,w)
    full=((w@mats)*w).sum(-1)
    var=(dot-full/n)/(n-1.)
    u=(full-dot)/(n*(n-1))
    np.testing.assert_allclose(u+var,dot/n,atol=1.e-12,rtol=1.e-10)
    pop_v=var[:,0]*(n-1)/n
    pop_u=full[:,0]/n**2
    z=np.stack([var,u],-1)
    p=np.stack([pop_v,pop_u],-1)
    return (z.mean(0),p.mean(0)) if averages else (z,p)


def gram(g,i,j):
    return g[:,i,:,j,:]


def combine(vx,vy,bias):
    delta=vy-vx
    assert (vx>0).all() and np.isfinite(vx).all()
    return np.stack((delta,bias,delta+bias),axis=-1)/vx[...,None]


def compare(g,w):
    assert g.shape==(2,4,w.shape[-1],4,w.shape[-1])
    n=w.shape[-1]
    per=[evaluate(gram(g,i,i),w,False) for i in range(4)]
    for m,b in PAIRS:
        i,j=COLUMNS.index(m),COLUMNS.index(b)
        a,h=per[j]
        c,k=per[i]
        d=gram(g,i,i)+gram(g,j,j)-gram(g,i,j)-gram(g,j,i)
        e,l=evaluate(d,w,False)
        ratios=combine(a[:,:,0].mean(0),c[:,:,0].mean(0),e[:,:,1].mean(0))
        center=combine(h[:,0].mean(0),k[:,0].mean(0),l[:,1].mean(0))
        point=ratios[0]
        dif=ratios[1:]-center
        assert np.isfinite(dif).all()
        rows=dict(control=float(a[:,0,0].mean()),candidate=float(c[:,0,0].mean()),
                  norm2=float(e[:,0,1].mean()),difference_variance=float(e[:,0,0].mean()),
                  per_card_pair=combine(a[:,0,0],c[:,0,0],e[:,0,1]).tolist())
        np.testing.assert_allclose(rows['norm2']+rows['difference_variance']/n,l[:,1].mean(),atol=1.e-10)
        yield m+'_minus_'+b,point,dif,rows


def raw_trace(g):
    """Channels are total T, first-pair F, swapped first-pair H. R=T-F."""
    n=g.shape[-1]
    assert g.shape==(2,3,n,3,n)
    cov=np.empty((3,3))
    mean=np.empty_like(cov)
    for i in range(3):
        for j in range(3):
            result,_=evaluate(gram(g,i,j),np.ones((2,1,n)))
            cov[i,j],mean[i,j]=result[0]
    np.testing.assert_allclose(cov,cov.T,atol=1.e-12)
    assert cov[0,0]>0 and np.linalg.eigvalsh(cov).min()>=-1.e-9*cov[0,0]
    x=np.array([[0,1,0],[1,-1,0],[0,0,1.]])
    c=x@cov@x.T
    standard=cov[0,0]
    part=c/standard
    np.testing.assert_allclose(part[:2,:2].sum(),1.,atol=1.e-10)
    inc=(.25*c[2,2]-c[0,2]-c[1,2])/standard
    y=np.array([1,0,-.5])
    np.testing.assert_allclose(y@cov@y/standard,1+inc,atol=1.e-10)
    return dict(total=float(standard),first=float(part[0,0]),rest=float(part[1,1]),
                twice_cross=float(2*part[0,1]),first_change=float(.25*part[2,2]-part[0,2]),
                rest_covariance_change=float(-part[1,2]),raw_change=float(inc),
                shift=float(.25*mean[2,2]/standard),covariance=c.tolist())


def analyze(groups,raw,reps=REPS,seed=SEED):
    assert list(groups)==list(raw)==list(ARMS)
    n=groups[ARMS[0]].shape[-1]
    weights=draw(n,reps,seed)
    arm_stats={}
    radius=[]
    vals=[]
    for m in ARMS:
        assert raw[m].shape[-1]==n
        arm_stats[m]=dict(unstandardized=raw_trace(raw[m]),pairs={})
        for label,point,diff,row in compare(groups[m],weights):
            se=diff.std(0,ddof=1)
            assert np.all(se>0)
            scale=np.abs(diff/se)
            radius.append(scale.max(1))
            rows={}
            for i,name in enumerate(STAT):
                y=point[i]
                rows[name]=dict(value=float(y),se=float(se[i]),
                                single=(y-np.percentile(diff[:,i],[97.5,2.5])).tolist())
                vals.append(rows[name])
            arm_stats[m]['pairs'][label]=dict(**row,metrics=rows)
    assert len(vals)==45
    limit=float(np.percentile(np.maximum.reduce(radius),95))
    for r in vals:
        d=limit*r['se']
        r['joint']=[r['value']-d,r['value']+d]
    for v in arm_stats.values():
        v['improved']=v['pairs']['updated_minus_original']['metrics']['error']['joint'][1]<0.
    return dict(family=len(vals),seed=seed,replicates=reps,per_pair=n,multiplier=limit,arms=arm_stats)
