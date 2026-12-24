"""Compare endpoints in one fixed high-risk decile. Keep changes within and across paths distinct."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from cooldown_bands import load_inputs,select,interval,sample,STAMP,digest
from score_bands import measure


def terms(last):
    rows=[]
    prior=None
    for n,arms in select(last).items():
        current=[v+str(n) for v in arms]
        for i in (1,2):
            rows.append(('relative',n,i,current[0],current[i]))
        if prior:
            for i in (0,1,2):
                rows.append(('longer',n,i,prior[i],current[i]))
        prior=current
    return rows


def compute(panel,w,slots,last,reps):
    assert w.shape==slots.shape and 0<=w.min()<=w.max()<=1
    assert np.isclose(w.mean(),.1,atol=1.e-12,rtol=0)
    batches=[w]
    results=[]
    for group,n,i,a,b in terms(last):
        pair=np.stack([panel[a],panel[b]])[None]
        delta=(panel[b]==0).astype(np.int8)-(panel[a]==0).astype(np.int8)
        high=measure(pair,w)
        low=measure(pair,1-w)
        np.testing.assert_allclose([high['net']+low['net'],high['n']+low['n']],[delta.sum(),w.size],rtol=0,atol=1.e-8)
        results.append(dict(group=group,end=n,arm=i,first=a,second=b,high=high,other=low,
                            difference=high['per_10k']-low['per_10k']))
        batches.extend((w*delta,(1-w)*delta))
    z=sample(np.stack(batches,-1),slots,reps)
    mass=z[:,0]
    assert np.all((mass>0)&(mass<1))
    fits={}
    for i,r in enumerate(results):
        x=z[:,2*i+1]*1.e4/mass
        y=z[:,2*i+2]*1.e4/(1.-mass)
        r.update(high_ci=interval(x),other_ci=interval(y),difference_ci=interval(x-y))
        fits.setdefault(r['group'],[]).append(abs((x-y)-r['difference']))
    radii={k:float(np.percentile(np.stack(v,1).max(1),95)) for k,v in fits.items()}
    for x in results:
        s=radii[x['group']]
        x['joint']=[x['difference']-s,x['difference']+s]
    return dict(last=last,rows=results,radii=radii,reps=reps)


def run(root,last):
    panel,slots,w,origin,files,totals,_=load_inputs(root,last)
    result=compute(panel,w,slots,last,5000)
    ref=Path(f'tailBands{last}.json')
    d=json.loads(ref.read_bytes())
    assert d['files']==files and d['source']==origin and d['totals']==totals
    for r in result['rows']:
        assert r['high']['net']+r['other']['net']==totals[r['second']]-totals[r['first']]
        if r['group']=='relative':
            key=('plain' if r['arm']==1 else 'tree')+str(r['end'])
            for band in ('high','other'):
                assert r[band]==d['results'][key]['groups'][band]['after']
    return dict(**result,manifest=STAMP,reference=digest(ref),totals=totals)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))
