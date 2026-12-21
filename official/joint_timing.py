"""Descriptive checks for early contacts and dependence on one validation slot."""
import json
import numpy as np

BINS=(1,2,6,33,351,376)


def timing(flags,age,slots,success):
    """One outcome per matched trial, with safety taking precedence over other flags."""
    assert age.shape==slots.shape==success.shape and flags.shape==age.shape+(5,)
    assert np.isin(flags,[0,1]).all() and flags.any(-1).all()
    assert (age>=1).all() and (age<=375).all() and (slots>=0).all()
    safety=flags[...,:3].any(-1)
    timeout=~safety&~flags[...,3].astype(bool)
    assert np.array_equal(success,(~safety)&(~timeout))
    assert (age[timeout]==375).all() and (flags[...,4][timeout]==1).all()
    def measure(mask):
        ends=np.histogram(age[mask],bins=BINS)[0]
        _,count=np.unique(slots[mask],return_counts=True)
        assert int(ends.sum())==int(count.sum())
        return dict(episodes=int(mask.sum()),by_action=ends.tolist(),
                    slots=len(count),max_per_slot=int(count.max(initial=0)))
    return dict(safety=measure(safety),with_contact=measure(flags[...,1].astype(bool)),
                timeout=measure(timeout),all_failed=measure(~success.astype(bool)))


def leave_one_slot(delta,slots):
    """Recompute the equal-task mean after omitting all occurrences of one visited slot."""
    assert delta.shape==slots.shape and delta.ndim==2 and np.isin(delta,[-1,0,1]).all()
    base=delta.mean()
    values=[]
    for row,ids in zip(delta,slots,strict=True):
        _,ix=np.unique(ids,return_inverse=True)
        n=np.bincount(ix)
        assert len(n)>=2
        d=np.bincount(ix,weights=row)
        new=(row.sum()-d)/(len(row)-n)
        values.extend(base+(new-row.mean())/len(delta))
    return dict(slots=len(values),pp=100*float(base),
                min_pp=100*float(min(values)),max_pp=100*float(max(values)))


def diagnostics(bank,keys,names,ys,slots,pairs):
    """Call after matched.audit. Slots, outcomes and lengths share the trial order."""
    assert slots.shape==(5,4096)
    assert sum(len(np.unique(g)) for g in slots)==len(np.unique(slots))
    models={}
    checks={}
    for i,(key,name,y) in enumerate(zip(keys,names,ys,strict=True)):
        trials=json.loads((bank/(key+'.json')).read_text())['trials']
        def read(field):
            x=np.array([r[field] for r in trials])
            assert x.shape[:2]==(8,2560)
            shape=x.shape[2:]
            return x.reshape(8,5,512,*shape).swapaxes(0,1).reshape(5,4096,*shape)
        assert np.array_equal(slots,read('slots'))
        m=timing(read('outcome'),read('length'),slots,y)
        diff=1-y
        m['failures_by_seed']=diff.reshape(5,8,512).sum((0,2)).tolist()
        assert sum(m['failures_by_seed'])==m['all_failed']['episodes']
        models[name]=m
        for j in range(i):
            tag=name+'_minus_'+names[j]
            result=leave_one_slot(y-ys[j],slots)
            assert abs(result['pp']-pairs[tag]['macro']['pp'])<1e-10
            checks[tag]=result
    assert set(checks)==set(pairs)
    return dict(action_ranges=[[a,b-1] for a,b in zip(BINS[:-1],BINS[1:],strict=True)],
                models=models,leave_one_slot=checks)
