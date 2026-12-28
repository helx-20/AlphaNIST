"""Registered endpoint family. Re-evaluate all measured models with the same inference multiplier."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from hundred_stats import SEED,draw_by_task,CODES,PAIRS
from hundred_scale_panel import inspect,spec,START,CELLS,digest
from probe_stats import intervals

ALL=('start',*(m+str(a) for a in (88,92,100) for m in CODES))


def effects(x):
    assert x.shape[-1]==len(ALL)==10
    v=dict(zip(ALL,np.moveaxis(x,-1,0),strict=True))
    out={p+'_'+q:v[p+'100']-v[q+'100'] for p,q in PAIRS}
    for m in CODES:
        for ref in ('start',m+'88',m+'92'):
            out[m+'100_'+ref]=v[m+'100']-v[ref]
    assert len(out)==12
    return out


def compare(entries,slots,reps=5000):
    keys=[START,*CELLS]
    assert list(entries)==keys and slots.shape[:2]==(5,5)
    x=np.stack([entries[key]['clean'] for key in keys],-1)
    assert x.dtype==np.bool_ and x.shape==(*slots.shape,len(ALL))
    s=x.sum((0,1,2))
    dif=effects(s*(100./slots.size))
    boot=effects(draw_by_task(x,slots,reps).mean(0))
    result=intervals(dif,boot,tuple(dif))
    return dict(**result,keys=dict(zip(ALL,keys,strict=True)),seed=SEED,draws=reps,
                successes=dict(zip(ALL,s.tolist(),strict=True)),trials=slots.size)


def compute(root):
    f=Path('hundredScaleCheck103.json')
    before=f.read_bytes()
    assert before==(spec.HERE/f.name).read_bytes()
    report,panel,slots=inspect(root,'hundred',True)
    assert json.loads(before)==json.loads(json.dumps(report,allow_nan=False))
    data=compare(panel,slots)
    for k,key in data['keys'].items():
        assert report['totals'][key]['success']==data['successes'][k]
    return dict(**data,source=f.name,sha=digest(f),slots=37530)


if __name__=='__main__':
    assert len(sys.argv)==2
    torch.set_num_threads(2)
    print(json.dumps(compute(Path(sys.argv[1])),indent=2,allow_nan=False))
