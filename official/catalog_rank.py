"""Endpoint sensitivity on original, matched slots. No re-ranking enters the training lock."""
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import torch

from catalog_suite import study
from fixed_five import verify,SEEDS,STAMP
from rank_sensitivity import draw,ranked
from replica_choice import check,freeze,ORDER,CONTROL
from replica_metric import check_slots
from state_risk import digest


def assessment(z,slots,names,reps=5000):
    assert len(names)==len(set(names))==z.shape[-1]>=2 and z.shape[:-1]==slots.shape
    assert z.dtype.kind=='i' and np.isin(z,(-1,0,1)).all()
    # All methods within one lane use the same binary control.
    assert (z.max(-1)-z.min(-1)<=1).all()
    total=z.sum((0,1,2))
    main=total*100./slots.size
    resamples=np.round(draw(z,slots,reps),12)
    deviation=resamples-main
    rank=ranked(resamples)
    base=ranked(total[None,:])[0]
    omit=total[None,:]-z.sum((1,2))
    reduced=ranked(omit)
    radius=float(np.percentile(np.abs(deviation).max(1),95))
    width=float(np.percentile(np.ptp(deviation,axis=1),95))
    def band(value,r):
        return [float(value-r),float(value+r)]
    methods={}
    for j,m in enumerate(names):
        methods[m]=dict(net=int(total[j]),pp=float(main[j]),rank=int(base[j]),
                        individual=np.percentile(resamples[:,j],[2.5,97.5]).tolist(),
                        simultaneous=band(main[j],radius),first=int((rank[:,j]==1).sum()),
                        frequency=np.bincount(rank[:,j],minlength=len(names)+1)[1:].tolist(),
                        omitted=omit[:,j].tolist(),omitted_rank=reduced[:,j].tolist())
    assert sum(r['first'] for r in methods.values())==reps
    pairs={}
    maximum=np.zeros(reps)
    for i,j in combinations(np.argsort(base),2):
        x,y=names[i],names[j]
        a,b=main[i],main[j]
        assert a>=b
        maximum=np.maximum(maximum,np.abs(deviation[:,i]-deviation[:,j]))
        pairs[x+'_minus_'+y]=dict(left=x,right=y,net=int(total[i]-total[j]),pp=float(a-b),
                                 simultaneous=band(a-b,width))
    assert np.array_equal(maximum,np.ptp(deviation,axis=1))
    ordered=[names[j] for j in np.argsort(base)]
    return dict(reps=reps,order=ordered,methods=methods,pairs=pairs,
                baseline_radius=radius,pair_radius=width,omitted_tables=list(SEEDS),
                lead=pairs[ordered[0]+'_minus_'+ordered[1]])


def run(root):
    choice=Path('replicaChoice63.json')
    lock=json.loads(choice.read_bytes())
    winner=check(lock)
    f=Path('catalog59.json')
    full=json.loads(f.read_bytes())
    raw,panels,slots=study(root,59000)
    check_slots(slots)
    verify(full)
    assert all(full[k]==v for k,v in raw.items()) and freeze(raw)==lock
    assert full['bootstrap']==5000 and full['reference']==CONTROL and full['closed_endpoint']
    ctrl=(panels[CONTROL][0]==0).astype(np.int8)
    z=np.stack([(panels[k][0]==0).astype(np.int8)-ctrl for k in ORDER],-1)
    data=assessment(z,slots,ORDER,full['bootstrap'])
    assert data['order'][0]==winner and data['methods'][winner]['net']==lock['margin']
    assert len(data['methods'])==7 and len(data['pairs'])==21
    for m,row in data['methods'].items():
        known=full['pairs'][m+'_minus_'+CONTROL]['outcomes']['clean']
        assert known['net']==row['net']==lock['scores'][m]-lock['scores'][CONTROL]
        assert [row['net']-v for v in known['by_bank']]==row['omitted']
        k=known['macro']
        np.testing.assert_allclose([row['pp'],*row['individual']],[k['pp'],*k['interval']],atol=1.e-10,rtol=0)
    return dict(choice=digest(choice),report=digest(f),selected=winner,baseline=CONTROL,
                trials=slots.size,manifest=STAMP,slots=37530,at=59000,**data)


if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
