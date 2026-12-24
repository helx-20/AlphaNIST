"""Matched-arm success paths and a single family of 21 slot-paired contrasts."""
import numpy as np

from rank_sensitivity import draw_by_task

AGES=(73,74,75,76)
ARMS=('plain','duration','head')
PAIRS=(('duration','plain'),('head','plain'),('head','duration'))
STAT=('73','74','75','76','average','slope','late_minus_early')
LINEAR=np.vstack((np.eye(4),np.full(4,.25),np.arange(1,5)/30.,np.array([-1,-1,1,1])/2.))


PRICE=('plain','head','price')


def pair_keys(arms):
    assert arms in (ARMS,PRICE)
    a,b,c=arms
    return ((b,a),(c,a),(c,b))


def contrasts(d):
    """Last dimensions are method and checkpoint. Outputs follow PAIRS and STAT."""
    assert d.shape[-2:]==(3,4) and np.isfinite(d).all()
    p,t,h=np.moveaxis(d,-2,0)
    gap=np.stack([t-p,h-p,h-t],axis=-2)
    return gap@LINEAR.T


def intervals(observed,samples):
    assert observed.shape==(3,7) and samples.shape[1:]==(3,7) and len(samples)>=100
    assert np.isfinite(samples).all() and np.isfinite(observed).all()
    se=samples.std(axis=0,ddof=1)
    assert (se>1.e-11).all(), 'need nondegenerate paired variation for each registered contrast'
    dev=np.abs((samples-observed)/se)
    q=float(np.percentile(dev.max(axis=(1,2)),95))
    lower=observed-q*se
    upper=observed+q*se
    return q,se,lower,upper,np.percentile(samples,[2.5,97.5],axis=0)


def analyze(y,slots,reps=5000,*,arms=ARMS):
    """y indexes bank, task, lane, method, age. One draw for the entire tensor."""
    assert y.shape==(*slots.shape,3,4) and slots.shape[:2]==(5,5) and y.dtype==np.bool_
    task=y.mean(axis=(0,2))*100.
    value=contrasts(task)
    point=value.mean(axis=0)
    x=draw_by_task(y.reshape(*slots.shape,12).astype(np.int8),slots,reps)
    boot=contrasts(x.mean(0).reshape(reps,3,4))
    np.testing.assert_allclose(point,contrasts(y.mean(axis=(0,1,2))*100.),atol=1.e-10,rtol=0)
    q,se,lo,hi,limits=intervals(point,boot)
    result={}
    for j,(a,b) in enumerate(pair_keys(arms)):
        rows={}
        for i,k in enumerate(STAT):
            rows[k]=dict(pp=float(point[j,i]),se=float(se[j,i]),
                         single=limits[:,j,i].tolist(),joint=[float(lo[j,i]),float(hi[j,i])],
                         by_task=value[:,j,i].tolist())
        end=rows['76']
        rows['endpoint_per_thousand']={k:(np.asarray(v)/4.).tolist() for k,v in end.items()}
        result[a+'_minus_'+b]=dict(stats=rows,positive_average=bool(lo[j,4]>0),
                                  positive_all=bool((lo[j,4:]>0).all()))
    return dict(labels=list(STAT),arms=list(arms),ages=list(AGES),replicates=reps,
                seed=7341,family=21,multiplier=q,comparisons=result)
