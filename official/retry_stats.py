"""Retry the same benchmark start. Average over other draws before pooling anchors."""
import numpy as np


def separate(x,unit):
    # Leave out the complete matching trial, including its independently simulated copies.
    assert unit.ndim==1 and unit.dtype.kind in 'iu' and x.ndim==2 and len(x)==len(unit)
    assert (unit>=0).all() and np.isfinite(x).all()
    n=np.bincount(unit)[unit]
    s=np.stack([np.bincount(unit,v)[unit] for v in x.T],1)
    return n>1,(s-x)/np.maximum(1,n[:,None]-1)


def bins(values,unit,cell):
    # Pre-existing score. Set cut points once on distinct starts within bank and task.
    assert unit.shape==values.shape==cell.shape and np.isfinite(values).all()
    u,idx,rev=np.unique(unit,return_index=True,return_inverse=True)
    assert np.array_equal(cell[idx][rev],cell)
    z=np.bincount(rev,values)/np.bincount(rev)
    labels=np.zeros(len(u),int)
    for k in np.unique(cell):
        use=cell[idx]==k
        q=np.quantile(z[use],np.arange(1,10)/10.)
        labels[use]=k*10+np.searchsorted(q,z[use],side='left')
    return labels[rev]


def summarize(source,mask,trial,unit,task):
    use=(source&mask)
    return dict(n=int(use.sum()),starts=len(np.unique(unit[use])),
                total=trial[use].sum(0),
                tasks=[dict(anchors=((task==j)&use).sum(),
                            totals=trial[(task==j)&use].sum(0)) for j in range(5)])


def estimate(tab):
    # columns hold n, same force/failure, other force/failure, other peak for each source.
    # source 0 = endpoint force, 1 = successful with peak, 2 = successful and clear.
    assert tab.ndim==4 and tab.shape[-2:]==(3,6)
    total=tab.sum(1)
    assert (total[:,:,0]>0).all()
    rates=total[:,:,1:]/total[:,:,[0]]
    pos=tab[:,:,1,0]
    clear=tab[:,:,2]
    assert ((pos==0)|(clear[:,:,0]>0)).all()
    ctrl=(pos[:,:,None]*clear[:,:,1:]/np.maximum(1,clear[:,:,[0]])).sum(1)/total[:,1,0,None]
    assert np.isfinite(ctrl).all() and (ctrl>=0).all() and (ctrl<=1+1.e-10).all()
    diff=rates[:,1]-ctrl
    return dict(terminal=rates[:,0],transient=rates[:,1],clear=rates[:,2],
                reference=ctrl,difference=diff)


def effects(t):
    z=estimate(t)
    x=z['terminal']
    # Rates per anchor. Ten contrasts, same family. Binning fixed across draws.
    return dict(same_terminal=x[:,0],other_terminal=x[:,2],
                same_minus_other=x[:,0]-x[:,2],same_lift=z['difference'][:,0],
                other_lift=z['difference'][:,2],other_failure_lift=z['difference'][:,3],
                peak_repeat_lift=z['difference'][:,4],other_transient=z['transient'][:,2],
                other_reference=z['reference'][:,2],other_transient_failure=z['transient'][:,3])


def joint(group,trial,keep,unit,strata,count=10000,seed=1272501):
    assert trial.shape==(len(group),5) and keep.dtype==bool and np.isin(group,[-1,0,1,2]).all()
    assert np.isfinite(trial).all() and (trial>=0).all() and (trial<=1+1.e-12).all()
    assert group.shape==keep.shape==unit.shape==strata.shape
    # Exclude singletons. Include even non-anchor outcomes inside the resampled clusters.
    u,i,ix=np.unique(unit[keep],return_index=True,return_inverse=True)
    b=strata[keep][i]
    assert np.array_equal(b[ix],strata[keep]) and (np.bincount(ix)>=2).all()
    part=np.zeros((len(i),3,6))
    v=np.column_stack((np.ones(keep.sum()),trial[keep]))
    for j in range(3):
        g=group[keep]==j
        np.add.at(part[:,j],ix[g],v[g])
    keys=np.unique(b)
    observed=np.stack([part[b==j].sum(0) for j in keys])[None,...]
    ref=estimate(observed)
    base=effects(observed)
    assert len(base)==10
    rng=np.random.default_rng(seed)
    boot=np.zeros((count,len(keys),3,6))
    for k,j in enumerate(keys):
        z,m=np.unique(part[b==j].reshape(-1,18),axis=0,return_counts=True)
        # Joint resampling of initial states, compressing exactly equal rows only.
        boot[:,k]=(rng.multinomial(m.sum(),m/m.sum(),size=count)@z).reshape(count,3,6)
    rows=effects(boot)
    theta=np.array([float(x[0]) for x in base.values()])
    d=np.stack(list(rows.values()),1)-theta
    se=d.std(0,ddof=1)
    assert np.isfinite(d).all() and np.all(se>0)
    crit=float(np.quantile(np.max(np.abs(d)/se,axis=1),.95))
    return dict(count=count,seed=seed,clusters=len(u),strata=len(keys),critical=crit,
                raw=observed[0].sum(0),matched={k:v[0] for k,v in ref.items()},
                intervals={name:dict(value=a,se=e,joint=[a-crit*e,a+crit*e])
                           for name,a,e in zip(base,theta,se,strict=True)})
