"""Eight original-noise checkpoints only. Preserve a 44-comparison normal guard."""
import json
import sys
from pathlib import Path
from statistics import NormalDist
import numpy as np
import torch
from opposed_full import native_points,native,FILES,read
from opposed_stats import intervals,design,labels,draw_by_task,AGES,REF,NEW,RESULTS

ORDER=tuple(('native',m,a) for m in native.ARMS for a in AGES)
NAMES=tuple(f'{m}_{k}' for m in REF for k in labels(8))
FLOOR=NormalDist().inv_cdf(1.-.05/88.)
assert len(NAMES)==22 and len(ORDER)==24


def contrast(x):
    assert x.shape[-1]==24 and np.isfinite(x).all()
    s,b,o=np.moveaxis(x.reshape(*x.shape[:-1],3,8),-2,0)
    v=np.concatenate([(o-s)@design(8).T,(o-b)@design(8).T],axis=-1)
    check=(s-b)@design(8).T
    np.testing.assert_allclose(v[...,11:]-v[...,:11],check,atol=1.e-10,rtol=0)
    return dict(zip(NAMES,np.moveaxis(v,-1,0),strict=True)),check


def decide(d):
    out={}
    for m in REF:
        cuts=[d[f'{m}_{k}']['joint'] for k in ('mean','slope','shift')]
        signs=[z[0]>0 if z else None for z in cuts]
        out[m]=dict(average=signs[0],slope=signs[1],shift=signs[2],
                    accelerating=None if None in signs else all(signs))
    return out


def adjust(d):
    assert d['family']==len(d['items'])==22 and tuple(d['items'])==NAMES
    old=d['critical']
    crit=max(FLOOR,old or 0.)
    for v in d['items'].values():
        if v['joint'] is None:
            assert v['se']<=1.e-11
            continue
        lo,hi=[v['pp']+z*crit*v['se'] for z in (-1,1)]
        assert lo<=v['joint'][0]<=v['joint'][1]<=hi
        v['joint']=[lo,hi]
        v['direction']='positive' if lo>0 else 'negative' if hi<0 else 'unresolved'
    d.update(critical=crit,max_z=old,normal_floor=FLOOR,registered=44,decisions=decide(d['items']))
    return d


def analyze(raw,slots,control,reps=5000):
    assert set(raw)==set(ORDER) and slots.shape[:2]==(5,5) and slots.dtype.kind in 'iu'
    data=[np.stack([raw[k][out] for k in ORDER],-1) for out in RESULTS]
    assert all(z.dtype==np.bool_ and z.shape==slots.shape+(24,) for z in data)
    assert (np.add.reduce(data,dtype=np.int8)==1).all()
    counts=np.stack([z.sum((0,2)) for z in data])
    assert counts.shape==(3,5,24) and (counts.sum(0)==5*slots.shape[2]).all()
    total=counts[0].sum(0)*(100./slots.size)
    x,prior=contrast(total)
    y,rep=contrast(draw_by_task(data[0],slots,reps).mean(0))
    assert control['family']==len(control['items'])==47 and control['seed']==7341 and control['draws']==reps
    for i,k in enumerate(labels(8)):
        v=control['items']['sprint_plain_'+k]
        np.testing.assert_allclose([prior[i],np.std(rep[:,i],ddof=1)],
                                   [v['pp'],v['se']],rtol=0,atol=1.e-10)
    result=adjust(intervals(x,y,NAMES))
    return dict(**result,seed=7341,draws=reps,strata=25,order=ORDER,
                counts=counts.tolist(),outcomes=RESULTS,checked=11)


def run(root):
    files={native.PRIOR:FILES[native.PRIOR]}
    sheet,slots,raw=native_points(root,files)
    ctrl=read(native.HERE/native.PRIOR,files)
    assert sheet['gate']==native.GATE==ctrl['gate']
    stats=analyze(raw,slots,ctrl['stats'])
    counts=np.asarray(stats['counts'])
    pairs={}
    for i,(_,m,a) in enumerate(ORDER):
        row=sheet['totals'][native.label(m,a)]
        for j,c in enumerate(('by_task','safety','timeout')):
            assert counts[j,:,i].tolist()==row[c]
        if m==NEW:
            p=native.evidence(a)['pairs']
            pairs[str(a)]=p
            for k in REF:
                np.testing.assert_allclose(stats['items'][f'{k}_{a}']['pp'],
                                           p[k]['clean']['net']/1024.,rtol=0,atol=1.e-10)
    return dict(**sheet,seal=native.LOCK,pairs=pairs,stats=stats)


if __name__=='__main__':
    torch.set_num_threads(2)
    assert len(sys.argv)==2
    print(json.dumps(run(Path(sys.argv[1])),indent=1,allow_nan=False))
