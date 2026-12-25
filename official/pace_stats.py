"""Paired changes by method, using a dedicated 32-step candidate denominator."""
import numpy as np
from stream_stats import normalize,summarize,tag,product
from stream_evidence import vector,compare,AGES,GROUPS,METRICS
from refit_stats import PAIRS,attribute
from pace_order import NAMES

PHASE=tuple(range(0,32,2))
SEED=76301225


def verdict(stats):
    if stats['invalid'] or not all(stats['scales'][k]['defined'] for k in METRICS):
        return None
    out={}
    for p in PAIRS:
        i=tag(NAMES,*p)
        r,d=[stats['scales'][k]['differences'][i]['joint'] for k in METRICS]
        assert np.isfinite([*r,*d]).all() and r[0]<r[1] and d[0]<d[1]
        out[i]=-1 if r[1]<0 and d[0]<=0 else 1 if r[0]>0 and d[1]>=0 else 0
    return out


def inference(x,reps=10000):
    # Check the additive accounting for the observed estimates and every resample.
    def identity(a):
        y=normalize(a)
        _,diff=product(y,PAIRS)
        np.testing.assert_allclose(diff[...,PAIRS.index((2,0))],
                                   diff[...,PAIRS.index((1,0))]+diff[...,PAIRS.index((2,1))],
                                   rtol=1.e-9,atol=1.e-7)
    stats=summarize(x,8,reps,SEED,(NAMES,PAIRS),cap_ref=0)
    assert stats['family']==10
    # The generic candidate list is not a selection rule for this diagnostic.
    stats.pop('viable')
    for row in stats['scales'].values():
        row.pop('passed')
        row.pop('worse')
    if not stats['invalid']:
        identity(x.sum((0,1)))
        rng=np.random.default_rng(SEED)
        for i in range(0,reps,250):
            w=rng.multinomial(96,np.full(96,1/96.),size=(min(250,reps-i),3))
            identity(np.einsum('bki,kij->bj',w.astype(float),x,optimize=True))
    stats['direction']=verdict(stats)
    return stats


def aggregate(units):
    x=np.stack([vector(t) for t in units]).sum(0)
    y=normalize(x)
    quota=sum(t['quota'] for t in units)
    labels=['eligible','ties','blocked','short','capacity','space','plan']
    counts={k:np.stack([t[k] for t in units]).sum(0) for k in labels}
    cols=['id','task','use','age','vec','steps','weight','pred','phase','parts']
    a={key:np.concatenate([t[key] for t in units]) for key in cols}
    use=a['use']
    assert use.shape==(len(a['vec']),4) and use.any(1).all()
    assert np.isin(a['task'],np.arange(5)).all() and np.isin(a['phase'],PHASE).all()
    assert a['parts'].shape==(len(use),2,3) and a['pred'].shape==(len(use),2)
    per_card=np.stack([t['usage'] for t in units])
    assert per_card.shape==(len(units),16,4,6)
    usage=per_card.sum(0)
    total_count=usage[:,:,4].sum(0)
    windows=per_card.reshape(len(units),4,4,4,6).sum(2)
    miss=windows[:,:,0,4]-windows[:,:,1,4]
    assert (miss>=0).all()
    assert np.array_equal(windows[:,:,0,4],windows[:,:,1,0])
    assert np.array_equal(miss,windows[:,:,1,1:4].sum(2))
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
        assert (a['age'][m]>=8).all() and (a['age'][m]<=128).all()
        z=schedules[name]=desc(m,j)
        z.update({k:int(counts[k][j]) for k in labels})
        assert z['n']+z['blocked']+z['short']==z['capacity']<=128*len(units)
        assert z['plan']==z['capacity']+z['space']
        assert z['plan']==(int(total_count[0]) if j==1 else len(units)*128)
        z.update(checks=(4,8,8,16)[j],nominal=128*len(units))
        assert z['plan']==int(usage[:,j,0].sum())
        assert z['steps'][1]==int(usage[:,j,5].sum())
        assert z['n']==int(usage[:,j,4].sum())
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
                columns=['offered','space','short','blocked','used','steps'],slots=usage.tolist(),
                windows=windows.sum(0).tolist(),mismatch=np.bincount(miss.ravel(),minlength=33).tolist(),
                overlap=(use.astype(int).T@use.astype(int)).tolist(),groups=list(GROUPS),phase=list(PHASE),
                ages=list(AGES),schedules=schedules,changes=changes,parts=['suffix','prefix','cross'])
