"""Changes between clean success, safety termination and timeout on matched validation trials."""
import json
import numpy as np
from matched import compare
from five import TASKS


LABELS=('success','safety','timeout')


def labels(flags):
    assert flags.shape[-1]==5 and np.isin(flags,[0,1]).all() and flags.any(axis=-1).all()
    # A simultaneous success or timeout cannot erase a safety termination.
    return np.where(flags[...,:3].any(-1),1,np.where(flags[...,3],0,2))


def pairs(a,b,slots,success):
    assert a.shape==b.shape==slots.shape and a.shape[0]==len(TASKS)
    assert np.isin(a,[0,1,2]).all() and np.isin(b,[0,1,2]).all()
    mats=np.stack([np.bincount(x*3+y,minlength=9).reshape(3,3) for x,y in zip(a,b,strict=True)])
    for t,name in enumerate(TASKS):
        r=success[name]
        assert int(mats[t,1:,0].sum())==r['gained']
        assert int(mats[t,0,1:].sum())==r['lost']
    rates={}
    for i,k in enumerate(LABELS[1:],1):
        diff=compare((a==i).astype(int),(b==i).astype(int),slots)
        rates[k]=diff['macro']
    assert abs(rates['safety']['pp']+rates['timeout']['pp']+success['macro']['pp'])<1e-10
    return dict(outcomes=mats.sum(0).tolist(),by_task=mats.tolist(),change_in_failure_pp=rates)


def validation(bank,keys,names,results,slots,success_pairs):
    """Use only after matched.audit verifies the common assignments and all models."""
    ys=[]
    for key,y in zip(keys,results,strict=True):
        trials=json.loads((bank/(key+'.json')).read_text())['trials']
        flags=np.array([r['outcome'] for r in trials])
        assert flags.shape==(8,2560,5)
        label=labels(flags).reshape(8,5,512).transpose(1,0,2).reshape(5,-1)
        assert np.array_equal(label==0,y)
        assert np.array_equal(np.array([r['slots'] for r in trials]).reshape(8,5,512)
                              .transpose(1,0,2).reshape(5,-1),slots)
        ys.append(label)
    out={}
    for i,name in enumerate(names):
        for j in range(i):
            key=name+'_minus_'+names[j]
            out[key]=pairs(ys[j],ys[i],slots,success_pairs[key])
    assert set(out)==set(success_pairs)
    return dict(labels=list(LABELS),rows='reference',columns='comparison',tasks=list(TASKS),pairs=out)
