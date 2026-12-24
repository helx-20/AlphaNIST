"""Budget-adjusted differences and joint bands for the preregistered price test."""
import numpy as np
from cycle_price import RULES
from cycle_rule import TIMES

assert RULES==('random','raw','calibrated','cal_ratio','ratio')
NAMES=RULES+('raw_vs_ratio','calibrated_vs_cal_ratio','cal_ratio_vs_ratio',
             'calibrated_vs_raw','interaction','calibrated_vs_ratio','calibrated_vs_random')
PRIMARY=('calibrated','calibrated_vs_ratio')
AGES=tuple(map(str,TIMES))+('all',)


def delta(x):
    assert x.shape[-1]==12 and np.isfinite(x).all()
    c,v=x[...,0:1],x[...,1:2]
    d,g=x[...,2:7],x[...,7:12]
    assert (c>0).all() and (d>=0).all()
    change=d*v-(c+d)*g
    rnd,raw,cal,cr,ratio=np.moveaxis(change,-1,0)
    pairs=np.stack((raw-ratio,cal-cr,cr-ratio,cal-raw,cal-raw-cr+ratio,cal-ratio,cal-rnd),-1)
    return (c*v)[...,0],np.concatenate((change,pairs),-1)


def paired(x,reps=10000,seed=767061):
    assert x.ndim==3 and x.shape[0]==4 and x.shape[-1]==12
    n=x.shape[1]
    assert n>1 and reps>=100
    age=x.mean(1)
    avg=np.vstack([age,age.mean(0)])
    base,point=delta(avg)
    ids=np.random.default_rng(seed).integers(0,n,size=(reps,4,n))
    draw=x[np.arange(4)[None,:,None],ids].mean(2)
    den,sample=delta(np.concatenate([draw,draw.mean(1,keepdims=True)],1))
    meta=dict(averages=avg.tolist(),seed=seed,replicates=reps,per_age=n,
              group=list(RULES),family=60,primary=list(PRIMARY))
    if (base<=0).any() or (den<=0).any():
        return dict(**meta,defined=False,change=point.tolist(),base=base.tolist(),
                    nonpositive=int((den<=0).sum()),decision=None,all_decision=None)
    p=point/base[:,None]
    b=sample/den[...,None]
    se=b.std(axis=0,ddof=1)
    assert b.shape==(reps,5,12)
    fixed=(np.ptp(b,axis=0)==0)|(se==0)
    z=np.where(fixed[None],0.,np.abs(b-p)/np.where(fixed,1.,se))
    main=np.zeros((5,12),dtype=bool)
    main[-1]=np.isin(NAMES,PRIMARY)
    assert main.sum()==2
    groups={'primary':main,'secondary':~main,'joint':np.ones_like(main)}
    mult={k:float(np.percentile(z[:,u].max(1),95)) for k,u in groups.items()}
    assert max(mult.values())==mult['joint']
    low,high=np.percentile(b,[2.5,97.5],axis=0)
    result={}
    for i,t in enumerate(AGES):
        row=result[t]={}
        for j,k in enumerate(NAMES):
            y=float(p[i,j])
            key='primary' if main[i,j] else 'secondary'
            v=dict(net=y,raw=float(point[i,j]),constant=bool(fixed[i,j]),family=key)
            if not fixed[i,j]:
                v.update(se=float(se[i,j]),single=[float(low[i,j]),float(high[i,j])])
                for a in (key,'joint'):
                    radius=float(se[i,j])*mult[a]
                    v[a]=[y-radius,y+radius]
            row[k]=v
    def passes(key):
        if fixed[main].any():
            return None
        return all(result['all'][k][key][1]<0 for k in PRIMARY)
    return dict(**meta,defined=True,multiplier=mult,comparisons=result,decision=passes('primary'),
                all_decision=passes('joint'))
