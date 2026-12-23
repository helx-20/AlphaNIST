"""Disentangle test failure types and clean switches on the fixed five banks."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from development_pairs import panels,estimate
from fixed_five import SEEDS,STAMP,TASKS
from five_replay import record
from search_outcomes import LABELS,moves,outcomes
from search_scoring import batch
from state_risk import digest


SUBSETS={9:('bandtotal',),10:('bytask',),12:('hazards','delays','afterfive','latehazard')}


def summarize(labels,times):
    assert labels.shape==times.shape==(5,5,4096)
    counts=np.stack([(labels==j).sum((0,2)) for j in range(4)],axis=1)
    assert (counts.sum(1)==20480).all()
    early={t:((labels==0)&(times<=t)).sum((0,2)).tolist() for t in (100,200,350,375)}
    assert early[375]==counts[:,0].tolist()
    return dict(counts=counts.sum(0).tolist(),tasks=counts.tolist(),clean_by=early)


def run(root):
    ys,ids,source=panels(root,SUBSETS)
    names={m:w for w,choices in SUBSETS.items() for m in choices}
    names['ordinary']=9
    review=root/'transport50'/'review'
    summary={}
    labels={}
    for m,w in names.items():
        file=review/f'develop{w}'/f'develop{w}.json'
        assert digest(file)==source[w]
        run=json.loads(file.read_bytes())
        rows=[]
        times=[]
        for b,s in enumerate(SEEDS):
            dest,key=record(review,w,s,m)
            p=dest/(key+'.json')
            assert digest(p)==run['records'][b]['models'][m]['record']
            data=json.loads(p.read_bytes())['trials']
            np.testing.assert_array_equal(batch([r['slots'] for r in data]),ids[b])
            flags=np.array([r['outcome'] for r in data])
            steps=np.array([r['length'] for r in data])
            rows.append(batch(outcomes(flags,steps)))
            times.append(batch(steps))
        value=labels[m]=np.stack(rows)
        assert np.array_equal(value==0,ys[m])
        summary[m]=summarize(value,np.stack(times))
    raw=labels['ordinary']
    new=labels['latehazard']
    switch=moves(raw,new)
    switch['tasks']=[moves(raw[:,i],new[:,i]) for i in range(5)]
    assert sum(q['net'] for q in switch['tasks'])==switch['net']
    pairs={f'latehazard_minus_{m}':dict(latehazard=1,**{m:-1}) for m in names if m!='latehazard'}
    compared=estimate(ys,ids,pairs)
    assert switch['net']==compared['latehazard_minus_ordinary']['net']
    flags={f'less_{name}':(raw==i).astype(np.int8)-(new==i).astype(np.int8)
           for i,name in enumerate(LABELS) if i}
    # Net reduction in a failure type need not be a switch to a clean result.
    from search_scoring import contrasts
    effects=contrasts(np.stack(list(flags.values()),axis=-1),ids,list(flags))
    for key,delta in flags.items():
        effects[key].update(net=int(delta.sum()),by_task=delta.sum((0,2)).tolist())
    assert sum(r['net'] for r in effects.values())==switch['net']
    return dict(exploratory=True,trials=int(ids.size),manifest=STAMP,inputs=source,
                tasks=TASKS,labels=LABELS,totals=summary,paired=compared,
                changes=switch,failure_reduction=effects)


if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
