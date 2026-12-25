"""Paired task strata from already frozen path gradients. Units are equivalent reference steps."""
import numpy as np
from fork_tasks_read import PRICE,COLS,TASKS,MAX

NBOOT=5000
GROUPS=dict(all=(0,1,2,3,4),gear_rj=(0,4),rest=(1,2,3),**{t:(j,) for j,t in enumerate(TASKS)})
BINS={'all':[0,1,2],'top':[0],'middle':[1],'bottom':[2]}
METRICS=('n','d','pred_d','raw','pred_raw','adam','disagree','failed','safety','w','w2','positive','suffix')


def rows(base,x,known,mode):
    assert mode in ('random','miss','price','ratio','target','outer','price_only','ratio_only')
    assert base.shape==(3,) and known.shape==(6,3,2) and x.shape[1]==len(COLS)
    c=dict(zip(COLS,x.T))
    band=x[:,13:16]
    np.testing.assert_allclose(band.sum(1),1.)
    if mode=='miss':
        pick=c['random']*c['unselected']
    elif mode=='price_only':
        pick=c['price']*(1.-c['ratio'])
    elif mode=='ratio_only':
        pick=c['ratio']*c['unselected']
    else:
        pick=c['random' if mode=='target' else mode]
    assert np.isin(pick,[0,1]).all() and pick.sum()<=(8 if mode=='outer' else 2)*MAX
    if mode=='target':
        assert pick.sum()==2*MAX
        pick=pick*c['eligible']/MAX
    values=np.column_stack([np.ones(len(x)) if k=='n' else c['w']**2 if k=='w2' else c[k] for k in METRICS])
    result=np.zeros((5,3,len(METRICS)))
    for j in range(5):
        m=c['task']==j
        result[j]=(band[m]*pick[m,None]).T@values[m]
    np.testing.assert_allclose(result.sum((0,1)),pick@values,rtol=3.e-12,atol=1.e-8)
    return result


def interval(a):
    finite=a[np.isfinite(a)]
    assert len(finite)>0
    return np.quantile(finite,[.025,.975]).tolist()


def cell(x,base,draw,adam,known=None):
    """x is summed within each paired batch, including zero-contribution batches."""
    assert x.ndim==2 and x.shape[1]==len(METRICS) and base.shape==(len(x),3)
    assert draw.shape[1]==len(x) and (draw.sum(1)==len(x)).all()
    obs=x.sum(0)
    n=obs[0]
    support=int((x[:,0]>0).sum())
    r=dict(zip(METRICS,obs.tolist()))
    if not adam:
        assert r.pop('adam')==0.
    total=draw@x[:,0]
    missing=int((total==0).sum())
    row=dict(total=r,batches=support,undefined=missing)
    if known is not None:
        row['eligible']=float(known[:,0].sum())
    if n<=0:
        return row,{}
    f=np.column_stack((x[:,3]/PRICE-x[:,1],x[:,4]/PRICE-x[:,2]))
    errors=f[:,0]-f[:,1]
    if known is None:
        k=x[:,0]
        z=f[:,1]
    else:
        k,z=known.T
        assert ((x[:,0]==0)|(k>0)).all()
    obs_k=k.sum()
    assert obs_k>0
    work=draw@np.c_[k,z,errors,x[:,5],x[:,1],base]
    count,pred,dev,g,d,c,raw,v=work.T
    usable=count>0
    ratios={}
    with np.errstate(divide='ignore',invalid='ignore'):
        ratios['pred']=pred/count
        ratios['error']=dev/count
        ratios['net']=(pred+dev)/count
    record=dict(pred=float(z.sum()/obs_k),error=float(errors.sum()/obs_k),net=float((z.sum()+errors.sum())/obs_k))
    if known is None and adam:
        assert (v>0).all() and (c>0).all()
        with np.errstate(divide='ignore',invalid='ignore'):
            ratios['adam']=(g*c/v-d)/count
        record['adam']=float((r['adam']*base[:,0].sum()/base[:,2].sum()-r['d'])/obs_k)
    row['step']=record
    row['undefined_denominator']=int((~usable).sum())
    assert all(np.array_equal(np.isfinite(z),usable) for z in ratios.values())
    if support>=10 and n>=30 and missing==0 and usable.all():
        row['pointwise']={name:interval(z) for name,z in ratios.items()}
    return row,ratios


def critical(pairs):
    """Joint centered bootstrap, descriptive family fixed by list and task group."""
    if not pairs:
        return {}
    dev=np.stack([r[k]-row['step'][k] for row,r,k in pairs],1)
    se=dev.std(axis=0,ddof=1)
    assert (se>0).all() and np.isfinite(se).all()
    mult=float(np.quantile(np.max(np.abs(dev/se),axis=1),.95))
    for (row,r,k),half in zip(pairs,mult*se):
        row.setdefault('joint',{})[k]=[row['step'][k]-float(half),row['step'][k]+float(half)]
    return dict(count=len(pairs),multiplier=mult)


def resample(lengths,seed,reps):
    rng=np.random.default_rng(seed)
    return np.hstack([rng.multinomial(n,np.full(n,1./n),size=reps) for n in lengths]).astype(float)


def analyze(strata,modes,seed,adam,full_tasks,reps=NBOOT):
    groups=[g for items in strata for g in items]
    xbase=np.stack([g[0] for g in groups])
    know=np.stack([g[2] for g in groups])
    counts=[len(p) for p in strata]
    assert (xbase[:,:2]>0).all() and ((xbase[:,2]>0)==adam).all()
    draws=resample(counts,seed,reps)
    out=dict(n=len(groups),strata=counts,seed=seed,
             raw_rate=float(xbase[:,1].sum()/xbase[:,0].sum()),
             adam_rate=float(xbase[:,2].sum()/xbase[:,0].sum()) if adam else None,detail={})
    family=[]
    for mode in modes:
        cells=out['detail'][mode]={}
        xs=np.stack([rows(*g,mode) for g in groups])
        for name,ix in GROUPS.items():
            if mode=='target' and not full_tasks and name!='all':
                continue
            z=xs[:,ix].sum(1)
            target=know[:,ix].sum(1) if name!='all' else know[:,5]
            cells[name]={}
            for label,ids in BINS.items():
                if mode in ('price','ratio','price_only','ratio_only','outer') and label!='all':
                    continue
                p=z[:,ids].sum(1)
                ref=target[:,ids].sum(1) if mode=='target' else None
                row,r=cell(p,xbase,draws,adam,ref)
                cells[name][label]=row
                if 'pointwise' not in row or name not in ('gear_rj','rest'):
                    continue
                if (mode=='miss' and label!='all') or mode in ('price','ratio'):
                    family.extend((row,r,k) for k in ['net','error']+(['adam'] if adam else []))
        for label,row in cells['all'].items():
            for k,v in row['total'].items():
                if len(cells)>1:
                    check=sum(cells[t][label]['total'][k] for t in TASKS)
                    assert np.isclose(check,v,rtol=1.e-10,atol=1.e-8)
    if 'price' in modes:
        for k in GROUPS:
            totals=[out['detail'][m][k]['all']['total'] for m in ('price','ratio','price_only','ratio_only')]
            for t in totals[0]:
                a,b,c,d=[row[t] for row in totals]
                assert abs((a-b)-(c-d))<=1.e-10*(1+sum(abs(z) for z in (a,b,c,d)))
    out['family']=critical(family)
    return out
