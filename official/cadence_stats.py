"""Clock comparisons conditioned on the common nominal limit, never the filled counts."""
import numpy as np
from stream_stats import normalize,summarize,tag
from stream_evidence import vector,compare,AGES,GROUPS,METRICS
from refit_stats import PAIRS,attribute
from cadence_order import NAMES

PHASE=tuple(range(0,32,2))
SEED=79251225


def gate(stats):
    stats['viable']=None
    if stats['invalid']:
        return stats
    for m in METRICS:
        row=stats['scales'][m]
        row['passed']=row['worse']=None
        if not row['defined']:
            continue
        def check(i,edge):
            return [row['differences'][tag(NAMES,i,j)]['joint'][edge] for j in (-1,0,1)]
        row['passed']=[NAMES[i] for i in (2,3) if max(check(i,1))<0.]
        row['worse']=[NAMES[i] for i in (2,3) if max(check(i,0))>0.]
    raw,adam=[stats['scales'][m] for m in METRICS]
    if raw['defined'] and adam['defined']:
        stats['viable']=[k for k in raw['passed'] if k not in adam['worse']]
    return stats


def inference(x,reps=10000):
    stats=summarize(x,32,reps,SEED,(NAMES,PAIRS),cap_ref=0)
    assert stats['family']==10
    return gate(stats)


def aggregate(units):
    x=np.stack([vector(t) for t in units]).sum(0)
    y=normalize(x)
    quota=sum(t['quota'] for t in units)
    labels=['eligible','ties','blocked','short','capacity']
    counts={k:np.stack([t[k] for t in units]).sum(0) for k in labels}
    cols=['id','task','use','age','vec','steps','weight','pred','phase','parts']
    a={key:np.concatenate([t[key] for t in units]) for key in cols}
    use=a['use']
    assert use.shape==(len(a['vec']),4) and use.any(1).all()
    assert np.isin(a['task'],np.arange(5)).all() and np.isin(a['phase'],PHASE).all()
    assert a['parts'].shape==(len(use),2,3) and a['pred'].shape==(len(use),2)
    total=x[5:].reshape(4,3)
    def desc(mask,j):
        real=a['vec'][mask].sum(0)
        terms=a['parts'][mask].sum(0)
        np.testing.assert_allclose(real[1:],terms.sum(1),rtol=1.e-9,atol=1.e-6)
        return dict(n=int(mask.sum()),w=float(a['weight'][mask].sum()),steps=a['steps'][mask].sum(0).tolist(),
                    real=real.tolist(),parts=terms.tolist(),pred=a['pred'][mask].sum(0).tolist())
    schedules={}
    fields=['by_age','by_task','by_phase']
    for j,name in enumerate(NAMES):
        m=use[:,j]
        assert (a['age'][m]>=32).all() and (a['age'][m]<=128).all()
        z=schedules[name]=desc(m,j)
        z.update({k:int(counts[k][j]) for k in labels})
        assert z['n']+z['blocked']+z['short']==z['capacity']<=128*len(units)
        times=np.array([t['ms'][j] for t in units])
        checks=(8,8,16,32)[j]
        z.update(checks=checks,nominal=128*len(units),ms=float(times.sum()),
                 ms_per_64=float(times.mean()),ms_per_check=float(times.mean()/checks),
                 ms_range=np.quantile(times,[.1,.5,.9]).tolist())
        z['by_age']=[desc(m&(a['age']>=lo)&(a['age']<hi),j) for lo,hi in zip(AGES,AGES[1:])]
        z['by_task']=[desc(m&(a['task']==i),j) for i in range(5)]
        z['by_phase']=[desc(m&(a['phase']==i),j) for i in PHASE]
        np.testing.assert_allclose(total[j],z['real'],rtol=1.e-10,atol=1.e-7)
        for k in fields:
            assert sum(u['n'] for u in z[k])==z['n']
            np.testing.assert_allclose(np.sum([u['real'] for u in z[k]],0),total[j],rtol=1.e-10,atol=1.e-6)
    changes={}
    for i,j in PAIRS:
        entry=changes[tag(NAMES,i,j)]={}
        for k in fields:
            data=np.array([[r['real'] for r in schedules[n][k]] for n in NAMES])
            entry[k]=attribute(y,i,j,(data[i]-(data[j] if j>=0 else 0.))/x[4])
        if j>=0:
            rows=np.stack([compare(t,i,j) for t in units]).sum(0)
            np.testing.assert_array_equal(rows[0,2:5],rows[0,5:8])
            for b,n in enumerate((i,j)):
                assert rows[:,b].sum()==schedules[NAMES[n]]['n']
                np.testing.assert_allclose(rows[:,2+3*b:5+3*b].sum(0),total[n],rtol=1.e-9,atol=1.e-6)
            entry['movement']=rows.tolist()
            entry['by_group']=attribute(y,i,j,(rows[:,2:5]-rows[:,5:8])/x[4])
    return dict(reference=int(x[0]),openings=int(x[4]),union=len(use),nominal=len(units)*128,quota_bound=quota,mean=y.tolist(),
                overlap=(use.astype(int).T@use.astype(int)).tolist(),groups=list(GROUPS),phase=list(PHASE),
                ages=list(AGES),schedules=schedules,changes=changes,parts=['suffix','prefix','cross'])
