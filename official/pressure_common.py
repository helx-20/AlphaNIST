"""Separate extra discovery on identical draws from the cost of making fewer new draws."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from pressure_report import worker,merge,DIVISORS,WIDTH,TICKS,SEEDS
from pool_evidence import inputs
from pool_publish import OFFICIAL
from state_risk import digest,load

STAGES=('matched','full_horizon','all_draws')


def cohorts(data,k):
    at,slots=data['draws']['resets'].numpy().astype(np.int64).T
    horizon=int(np.searchsorted(at//WIDTH,TICKS-350,side='right'))
    assert 0<k<=horizon<len(at) and (at[:k]//WIDTH<=TICKS-350).all()
    origin,index,_,_,_,weight=data['failures'].numpy().T
    order=np.argsort(at)
    ix=order[np.searchsorted(at[order],origin)]
    assert np.array_equal(origin,at[ix]) and np.array_equal(slots[ix],index)
    mass=np.bincount(ix,weights=weight,minlength=len(at))
    count=np.bincount(ix,minlength=len(at))
    assert np.array_equal(count>0,mass>0)
    return {stage:(slots[:n],mass[:n],count[:n]) for stage,n in zip(STAGES,(k,horizon,len(at)),strict=True)}


def summarize(rows):
    slots,weight,hits=[np.concatenate(v) for v in zip(*rows,strict=True)]
    failed=hits>0
    ids=np.unique(slots[failed])
    return dict(starts=len(hits),failed=int(hits.sum()),distinct=int(failed.sum()),
                slots=len(np.unique(slots)),failed_slots=len(ids),mass=float(weight.sum()),
                effective=float(weight.sum()**2/(weight@weight))),ids,failed,slots


def run(root):
    p=Path('pressure63.json')
    original=json.loads(p.read_bytes())
    assert original['parent']==OFFICIAL
    ref=inputs(root)
    k=[]
    rows={q:[] for q in DIVISORS}
    sample={q:[] for q in DIVISORS}
    for seed in SEEDS:
        d={}
        for q in DIVISORS:
            r=worker(seed,q,ref)
            sample[q].append(r)
            path=Path(f'pressure63a-{seed}-{q}.pt')
            assert digest(path)==r['info']['sha']
            d[q]=load(path)
        threshold=min(int((rec['draws']['resets'][:,0]//WIDTH<=TICKS-350).sum()) for rec in d.values())
        k.append(threshold)
        for q,v in d.items():
            rows[q].append(cohorts(v,threshold))
    methods={}
    paired={}
    for q in DIVISORS:
        total=original['diagnostics'][str(q)]
        assert total==merge(sample[q])
        previous=[]
        values={}
        for stage in STAGES:
            result,ids,hits,x=summarize([r[stage] for r in rows[q]])
            assert not len(np.setdiff1d(previous,ids))
            result['additional_slots']=len(ids)-len(previous)
            previous=ids
            values[stage]=result
            if stage=='matched':
                assert len(x)==sum(k)
                if q==0:
                    start,observed,base=x,hits,ids
                else:
                    assert np.array_equal(start,x)
                    plus,minus=(int(v.sum()) for v in (hits&~observed,observed&~hits))
                    gain,loss=len(np.setdiff1d(ids,base)),len(np.setdiff1d(base,ids))
                    assert plus-minus==hits.sum()-observed.sum() and gain-loss==len(ids)-len(base)
                    paired[str(q)]=dict(extra_starts=plus,missed_starts=minus,net_starts=plus-minus,
                                        extra_slots=gain,missed_slots=loss,net_slots=gain-loss)
        assert result['starts']==total['completed']+2*WIDTH
        assert result['failed']==total['failed'] and result['distinct']==total['distinct']
        assert result['failed_slots']==total['failure_slots']
        assert abs(result['effective']-total['failed_root_ess'])<1.e-7
        methods[str(q)]=values
    return dict(reference=digest(p),shared_full_horizon=k,last_birth=TICKS-350,
                comparisons=paired,groups=methods)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
