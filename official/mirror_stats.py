"""One clustered comparison. Three paths from the same source always stay together."""
import numpy as np
from mirror_order import NAMES

PAIRS=('opposite','independent','difference','vs_ac')
SCALES=('raw','adam')
SEED=7625133
REPS=10000


def values(q):
    t=q['steps'].astype(np.float64)
    v=q['gain']
    assert t.shape==(len(v),3) and v.shape==(*t.shape,2)
    a,b,c=t.T
    cost=np.stack(((a+b)/2.,(a+b+2*c)/4.,(a+c)/2.),1)
    np.testing.assert_array_equal(cost[:,0]-cost[:,1],(a+b-2*c)/4.)
    g=np.stack((v[:,0],(v[:,1]+v[:,2])/2.,v[:,1]),1)
    return np.concatenate((cost[:,:,None],g),axis=2)


def vector(q):
    return np.r_[q['base'],q['denominator'],values(q).sum(0).reshape(-1)]


def norm(x):
    x=np.asarray(x,np.float64)
    assert x.shape[-1]==14 and np.isfinite(x).all()
    assert (x[...,[0,1,4]]>0.).all()
    ref=x[...,1:4]/x[...,0:1]
    y=(x[...,5:]/x[...,4:5]).reshape(*x.shape[:-1],3,3)
    assert (ref>0.).all() and (y[...,0]>=0.).all()
    return ref,y


def metrics(x):
    ref,y=norm(x)
    c=ref[...,0,None,None]
    v=ref[...,None,1:]
    d=y[...,0:1]
    g=y[...,1:]
    assert (v-g>0.).all()
    z=((c+d)*(v-g))/(c*v)-1.
    return np.stack((z[...,0,:],z[...,1,:],z[...,0,:]-z[...,1,:],z[...,0,:]-z[...,2,:]),-1)


def status(rows):
    for k in ('opposite','difference'):
        if rows['raw'][k]['joint'][1]>=0. or rows['adam'][k]['joint'][0]>0.:
            return False
    return True


def inference(x,reps=REPS):
    assert x.ndim==3 and x.shape[0]==3 and x.shape[2]==14
    g=np.random.default_rng(SEED)
    n=x.shape[1]
    base=metrics(x.sum((0,1)))
    v=np.zeros((reps,14))
    for section in x:
        for i in range(0,reps,256):
            idx=g.integers(0,n,(min(256,reps-i),n))
            v[i:i+len(idx)]+=section[idx].sum(1)
    z=metrics(v)
    se=z.std(0,ddof=1)
    assert z.shape==(reps,2,4) and np.isfinite(z).all() and np.isfinite(se).all() and (se>0).all()
    maximum=np.abs((z-base)/se).max((1,2))
    critical=float(np.quantile(maximum,.95))
    assert np.isfinite(critical) and critical>0.
    rows={}
    for i,s in enumerate(SCALES):
        rows[s]={}
        for j,p in enumerate(PAIRS):
            val=float(base[i,j])
            err=float(se[i,j])
            h=critical*err
            rows[s][p]=dict(value=val,se=err,joint=[val-h,val+h])
    return dict(seed=SEED,reps=reps,family=8,critical=critical,scales=rows,passed=status(rows))


def breakdown(x,task,parts):
    ref,mean=norm(x)
    c=ref[0]
    v=ref[1:]
    d=mean[:,0]
    j=metrics(x)
    # Charge the extra cost at the unsplit rate; include each rule's realized cost in its gain.
    cost=d/c
    saving=-parts*(1.+cost[:,None,None])/(x[4]*v)
    task_term=(task[:,:,0,None]/c-task[:,:,1:]*(1.+cost[None,:,None])/v)/x[4]
    total=cost[:,None]+saving.sum(1)
    np.testing.assert_allclose(total,task_term.sum(0),atol=1.e-10,rtol=1.e-10)
    np.testing.assert_allclose(total[:2].T,j[:,:2],atol=1.e-10,rtol=1.e-10)
    np.testing.assert_allclose((total[0]-total[2]),j[:,3],atol=1.e-10,rtol=1.e-10)
    return dict(reference_mean=ref.tolist(),methods=mean.tolist(),cost=cost.tolist(),credit=saving.tolist(),
                per_task=task_term.tolist(),total=total.tolist())


def aggregate(units):
    task=np.zeros((5,3,3))
    moments=np.zeros((16,8))
    sums=np.zeros((3,4,2))
    duration=np.zeros(3)
    cross=np.zeros((3,3,3),np.int64)
    by_task=np.zeros((5,3,3),np.int64)
    common=quota=count=0
    for q in units:
        parts=q['bands']
        use=values(q)
        assert np.isin(q['task'],range(5)).all()
        np.add.at(task,q['task'],use)
        moments+=q['moments']
        sums+=np.stack((parts[:,0],(parts[:,1]+parts[:,2])/2.,parts[:,1]),1).sum(0)
        duration+=q['steps'].sum(0)
        common+=int(np.minimum(*q['steps'][:,:2].T).sum())
        count+=len(parts)
        quota+=q['quota']
        for k,(a,b) in enumerate(((0,1),(0,2),(1,2))):
            out=q['outcome']
            np.add.at(cross[k],(out[:,a],out[:,b]),1)
            np.add.at(by_task[:,k],(q['task'],out[:,k]),1)
    x=np.stack([vector(q) for q in units]).sum(0)
    np.testing.assert_allclose(task.sum(0).ravel(),x[5:],rtol=1.e-10,atol=1.e-6)
    assert (cross.sum((1,2))==count).all() and (by_task.sum((0,2))==count).all()
    assert (cross[0].sum(1)==cross[1].sum(1)).all() and (cross[1].sum(0)==cross[2].sum(0)).all()
    assert (cross[0].sum(0)==cross[2].sum(1)).all()
    info=breakdown(x,task,sums)
    assert (moments[0]>0).all() and (duration>0).all()
    normalized=moments[:10]/moments[0]
    means=moments[10::2]/duration[:,None]
    seconds=moments[11::2]/duration[:,None]
    return dict(reference=int(x[0]),openings=int(x[4]),quota=quota,union=count,
                duration=duration.astype(np.int64).tolist(),common=common,cross=cross.tolist(),
                task_outcomes=by_task.tolist(),task_inputs=task.tolist(),band_inputs=sums.tolist(),
                moments=moments.tolist(),synchronous=normalized.tolist(),means=means.tolist(),
                seconds=seconds.tolist(),methods=list(NAMES),**{k:v for k,v in info.items() if k!='methods'},
                contribution=info['methods'])
