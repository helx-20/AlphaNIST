"""Ten paired comparisons plus one interaction, and the directly measured cost of each rule."""
import numpy as np
from stream_stats import normalize,summarize,product,tag
from stream_evidence import vector,compare,AGES,GROUPS,METRICS
from refit_order import NAMES

PHASE=(0,8,16,24)
SEED=7621124
PAIRS=((0,-1),(1,-1),(2,-1),(3,-1),(1,0),(2,0),(3,0),(2,1),(3,1),(3,2))


def inference(x,reps=10000):
    stats=summarize(x,8,reps,SEED,(NAMES,PAIRS))
    viable=stats['viable']
    best=None
    if viable:
        d=stats['scales']['raw']['differences']
        best=min(viable,key=lambda k:(d[k+'_minus_old32']['joint'][1],NAMES.index(k)))
    return dict(**stats,best=best)


def attribute(x,i,j,parts):
    # Midpoint expansion is exact for this bilinear product. Shared observations cancel.
    c=x[0]
    v=x[1:3]
    a=x[3:].reshape(4,3)
    mid=(a[i]+(a[j] if j>=0 else 0.))*.5
    z=(v-mid[1:])*parts[:,:1]-(c+mid[0])*parts[:,1:]
    den,change=product(x,PAIRS,True)
    np.testing.assert_allclose(z.sum(0),change[:,PAIRS.index((i,j))],rtol=1.e-8,atol=5.e-8)
    return {m:(z[:,k]/den[k]).tolist() if den[k]>0. else None for k,m in enumerate(METRICS)}


def aggregate(units,*,names=NAMES,min_age=(32,8,32,8),head=(0,0,1,1)):
    x=np.stack([vector(t) for t in units]).sum(0)
    y=normalize(x)
    quota=sum(t['quota'] for t in units)
    labels=['eligible','ties','blocked','short']
    counts={k:np.stack([t[k] for t in units]).sum(0) for k in labels}
    cols=['id','task','use','age','vec','steps','weight','pred','phase','parts']
    a={key:np.concatenate([t[key] for t in units]) for key in cols}
    use=a['use']
    assert use.shape==(len(a['vec']),4) and use.any(1).all()
    assert np.isin(a['task'],np.arange(5)).all() and np.isin(a['phase'],PHASE).all()
    assert a['parts'].shape==(len(use),2,3) and a['pred'].shape==(len(use),2,2)
    total=x[5:].reshape(4,3)
    def desc(mask,j):
        real=a['vec'][mask].sum(0)
        terms=a['parts'][mask].sum(0)
        np.testing.assert_allclose(real[1:],terms.sum(1),rtol=1.e-9,atol=1.e-6)
        return dict(n=int(mask.sum()),w=float(a['weight'][mask].sum()),steps=a['steps'][mask].sum(0).tolist(),
                    real=real.tolist(),parts=terms.tolist(),pred=a['pred'][mask,head[j]].sum(0).tolist(),
                    both=a['pred'][mask].sum(0).tolist())
    schedules={}
    fields=['by_age','by_task','by_phase']
    for j,name in enumerate(names):
        m=use[:,j]
        assert (a['age'][m]>=min_age[j]).all() and (a['age'][m]<=128).all()
        z=schedules[name]=desc(m,j)
        z.update({k:int(counts[k][j]) for k in labels})
        assert z['n']+z['blocked']+z['short']==quota
        z['by_age']=[desc(m&(a['age']>=lo)&(a['age']<hi),j) for lo,hi in zip(AGES,AGES[1:])]
        z['by_task']=[desc(m&(a['task']==i),j) for i in range(5)]
        z['by_phase']=[desc(m&(a['phase']==i),j) for i in PHASE]
        np.testing.assert_allclose(total[j],z['real'],rtol=1.e-10,atol=1.e-7)
        for k in fields:
            assert sum(u['n'] for u in z[k])==z['n']
            np.testing.assert_allclose(np.sum([u['real'] for u in z[k]],0),total[j],rtol=1.e-10,atol=1.e-6)
    changes={}
    for i,j in PAIRS:
        entry=changes[tag(names,i,j)]={}
        for k in fields:
            data=np.array([[r['real'] for r in schedules[n][k]] for n in names])
            entry[k]=attribute(y,i,j,(data[i]-(data[j] if j>=0 else 0.))/x[4])
        if j>=0:
            rows=np.stack([compare(t,i,j) for t in units]).sum(0)
            np.testing.assert_array_equal(rows[0,2:5],rows[0,5:8])
            for b,n in enumerate((i,j)):
                assert rows[:,b].sum()==schedules[names[n]]['n']
                np.testing.assert_allclose(rows[:,2+3*b:5+3*b].sum(0),total[n],rtol=1.e-9,atol=1.e-6)
            entry['movement']=rows.tolist()
            entry['by_group']=attribute(y,i,j,(rows[:,2:5]-rows[:,5:8])/x[4])
    return dict(reference=int(x[0]),openings=int(x[4]),union=len(use),quota=quota,mean=y.tolist(),
                overlap=(use.astype(int).T@use.astype(int)).tolist(),groups=list(GROUPS),phase=list(PHASE),
                ages=list(AGES),schedules=schedules,changes=changes,parts=['suffix','prefix','cross'])
