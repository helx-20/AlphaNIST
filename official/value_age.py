"""Compare late and earlier validation outcomes at similar critic scores.

This is descriptive post-evaluation matching. It never fits a model, selects a
trajectory for training or supplies the policy with time information.
"""
from hashlib import sha256
from pathlib import Path
import json
import sys
import numpy as np
from five import TASKS
from value_check import arrays

LATE=320
EARLIER=(32,128,256)
WIDTHS=(.005,.01,.025)


def frame(trials,age):
    q,t,length,ok=arrays(trials,age)
    slots=np.asarray([r['slots'] for r in trials],dtype=np.int64)
    steps=np.array([r['length'] for r in trials])
    assert steps.shape==slots.shape and (slots>=0).all()
    selected=steps>age
    assert np.array_equal(steps[selected],length)
    return (q,t,slots[selected],~ok|(length>350),~ok)


def contrast(early,late,width):
    """One unit per late observation, shared evenly among its early matches."""
    assert 0<width<1
    q,t,s,a,b=early
    x,u,v,c,d=late
    for sample in (early,late):
        scores,task,slots,f,g=sample
        assert all(w.ndim==1 and w.shape==scores.shape for w in sample)
        assert len(scores)>0 and np.isfinite(scores).all()
        assert task.dtype.kind in 'ui' and slots.dtype.kind in 'ui'
        assert task.min()>=0 and task.max()<len(TASKS) and slots.min()>=0
        assert f.dtype==g.dtype==np.bool_ and (f>=g).all()
    columns=np.stack([q,a,b],axis=1)
    reference=np.zeros_like(q,dtype=np.float64)
    counterpart=np.zeros((len(x),3))
    count=np.zeros(len(x),dtype=np.int64)
    for task in range(len(TASKS)):
        ids=np.flatnonzero(t==task)
        order=ids[q[ids].argsort(kind='stable')]
        values=q[order]
        dst=np.flatnonzero(u==task)
        lo=np.searchsorted(values,x[dst]-width,side='left')
        hi=np.searchsorted(values,x[dst]+width,side='right')
        for j,l,h in zip(dst,lo,hi,strict=True):
            group=order[l:h]
            group=group[s[group]!=v[j]]
            if not len(group):
                continue
            count[j]=len(group)
            reference[group]+=1./len(group)
            counterpart[j]=columns[group].mean(0)

    def table(i):
        chosen=np.ones(len(x),dtype=bool) if i is None else u==i
        mask=chosen&(count>0)
        donor=reference if i is None else np.where(t==i,reference,0.)
        n=int(mask.sum())
        out=dict(available=int(chosen.sum()),matched=n,donors=int((donor>0).sum()))
        np.testing.assert_allclose(donor.sum(),n,atol=1e-8)
        if n:
            actual=np.stack([x,c,d],axis=1)[mask].mean(0)
            base=counterpart[mask].mean(0)
            np.testing.assert_allclose(base,donor@columns/n,atol=1e-10)
            assert np.abs(x[mask]-counterpart[mask,0]).max()<=width+1e-12
            out.update(median_donors=float(np.median(count[mask])),
                       max_donor_share=float(donor.max()/n))
            for j,key in enumerate(('risk','through_350','through_375')):
                out[key]=dict(early=float(base[j]),late=float(actual[j]),
                              delta_pp=float(100*(actual[j]-base[j])))
        return out
    by_task={key:table(i) for i,key in enumerate(TASKS)}
    total=table(None)
    for k in ('available','matched','donors'):
        assert total[k]==sum(g[k] for g in by_task.values())
    return dict(all=total,tasks=by_task)


def run(bank,comparison,values):
    assert sha256((bank/'bank.pt').read_bytes()).hexdigest()==values['bank']==comparison['bank']
    assert set(comparison['training'])==set(values['models'])
    result={}
    for arm,model in values['models'].items():
        key=comparison['keys'][arm]
        blob=(bank/(key+'.json')).read_bytes()
        assert sha256(blob).hexdigest()==model['validation_sha']
        assert model['sha']==comparison['training'][arm]['model']
        data=json.loads(blob)
        assert data['bank']==values['bank'] and len(data['trials'])==8
        samples={a:frame(data['trials'],a) for a in (*EARLIER,LATE)}
        for age,(q,task,slot,y,z) in samples.items():
            a=model['ages'][str(age)]['all']
            assert len(q)==a['through_350']['n']
            assert y.sum()==a['through_350']['failures'] and z.sum()==a['through_375']['failures']
            assert abs(q.mean()-a['through_350']['mean'])<1e-12
        result[arm]=dict(sha=model['sha'],validation_sha=model['validation_sha'],
                         contrasts=[dict(earlier=age,width=w,**contrast(samples[age],samples[LATE],w))
                                    for age in EARLIER for w in WIDTHS])
    return dict(bank=values['bank'],late=LATE,models=result)


if __name__=='__main__':
    obj=run(Path(sys.argv[1]),*(json.loads(Path(f).read_text()) for f in sys.argv[2:]))
    print(json.dumps(obj,indent=2,allow_nan=False))
