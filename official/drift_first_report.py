"""Audit applied commands, first-action events and paired changes on fixed lanes."""
from pathlib import Path
import json
import sys

import torch

from drift_first import SEED,PLANS,FLAGS,groups,plan,conditions
from drift_plan import LANES
from guard import limits
from state_risk import load,digest


def audit(d,focus,ids):
    assert d['seed']==SEED and d['flags']==list(FLAGS) and d['plans']==PLANS
    assert torch.equal(d['focus'],focus)
    slot=d['slots']
    assert torch.equal(slot,groups(focus,ids))
    target=torch.isin(slot,focus)
    assert target.sum()==1536 and (~target).sum()==1024
    assert torch.equal(ids.sort().values,slot.unique())
    counts=slot.bincount()
    assert (counts[focus]==128).all() and ((counts[slot[~target]]>=6)&(counts[slot[~target]]<=7)).all()
    assert d['threshold']==50. and d['bound'].shape==(7,)
    torch.testing.assert_close(d['bound'],limits('cpu',.9))
    rows=d['rows']
    policy={it:rows[str(it)]['actions'] for it in PLANS}
    tests=conditions(policy,d['bound'])
    assert list(rows)==list(tests)
    noise=[]
    for it in PLANS:
        mean,sd=(d['policy'][it][k] for k in ('mean','sd'))
        assert mean.shape==sd.shape==(LANES,8) and (sd>0).all()
        assert torch.equal(sd,sd[:1].expand_as(sd)) and torch.isfinite(mean).all()
        noise.append((policy[it]-mean)/sd)
    torch.testing.assert_close(*noise,atol=2.e-5,rtol=1.e-5)
    events={}
    for key,r in rows.items():
        f,force=r['flags'],r['force']
        assert r['signature']==d['base'] and torch.equal(r['actions'],tests[key])
        assert force.shape==(LANES,) and torch.isfinite(force).all() and (force>=0).all()
        assert f.dtype==torch.bool and f.shape==(LANES,6) and not f[:,[0,5]].any()
        assert torch.equal(force>d['threshold'],f[:,2])
        events[key]=f[:,1:4].any(1)
    def group(mask):
        n=int(mask.sum())
        ix=slot[mask]
        u=ix.unique()
        z={}
        for k,r in rows.items():
            fail=events[k][mask]
            force=r['force'][mask]
            by_slot=ix[fail].bincount(minlength=len(counts))[u]
            flags=r['flags'][mask]
            z[k]=dict(unsafe=int(fail.sum()),slot_mean=float((by_slot.double()/counts[u]).mean()),
                      affected=int((by_slot>0).sum()),always=int((by_slot==counts[u]).sum()),
                      flags=flags.sum(0).tolist(),simultaneous=int((fail&flags[:,4]).sum()),
                      force_p10_p50_p90=force.double().quantile(torch.tensor([.1,.5,.9],dtype=torch.double)).tolist())
        change={}
        for left,right in [('53000','repeat_53000'),('53000','54000'),('zero_open','zero_closed'),
                           *((i,j) for i in ('53000','54000') for j in
                             ('zero_open','zero_closed','hold_grip_'+i,i+'_cap',i+'_open',i+'_closed'))]:
            a,b=events[left][mask],events[right][mask]
            v=dict(first_only=int((a&~b).sum()),second_only=int((b&~a).sum()),both=int((a&b).sum()),
                   neither=int((~a&~b).sum()))
            assert sum(v.values())==n
            change[left+'_to_'+right]=v
        return dict(trials=n,slots=len(u),conditions=z,paired=change)
    return dict(max_noise_error=float((noise[0]-noise[1]).abs().max()),focus=group(target),
                other=group(~target),by_slot={str(int(s)):group(slot==s) for s in focus})


def run(root):
    focus,ids,models,panel=plan(root)
    path=root/'balanced20'/'drift53000'/'first.pt'
    d=load(path)
    assert d['panel']==panel and d['models']=={it:digest(path) for it,path in models.items()}
    summary=audit(d,focus,ids)
    return dict(source=digest(path),plans=PLANS,models=d['models'],panel=panel,seed=SEED,
                signatures=d['base'],threshold=d['threshold'],flags=d['flags'],bound=d['bound'].tolist(),**summary)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,indent=2))
