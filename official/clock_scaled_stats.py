"""Secondary comparisons at a common noise multiplier in a separate family."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import torch
from clock_compare import draw_by_task,SEED,PAIRS
from clock_scale_panel import inspect,START,CELLS,spec,digest
from probe_stats import intervals

CODES=('start','P','D','DR','F','A')


def compare(stage,entries,slots,reps=5000):
    assert stage=='clock'
    codes,pairs=CODES,PAIRS
    keys=[START,*list(CELLS)[:len(codes)-1]]
    assert list(entries)==keys and slots.shape[:2]==(5,5)
    x=np.stack([entries[key]['clean'] for key in keys],-1)
    assert x.dtype==np.bool_ and x.shape==(*slots.shape,len(codes))
    s=x.sum((0,1,2))
    draws=draw_by_task(x,slots,reps).mean(0)
    dif={};boot={}
    for l,r in pairs:
        i,j=codes.index(l),codes.index(r)
        label=l+'_'+r
        dif[label]=float(s[i]-s[j])*100/slots.size
        boot[label]=draws[:,i]-draws[:,j]
    result=intervals(dif,boot,tuple(dif))
    return dict(**result,keys=dict(zip(codes,keys,strict=True)),seed=SEED,draws=reps,
                successes=dict(zip(codes,s.tolist(),strict=True)),tests=slots.size)


def compute(root,stage):
    assert stage=='clock'
    f=Path('clockScaleCheck97.json')
    before=f.read_bytes()
    assert before==(spec.HERE/f.name).read_bytes()
    report,panel,slots=inspect(root,stage,True)
    assert json.loads(before)==json.loads(json.dumps(report,allow_nan=False))
    data=compare(stage,panel,slots)
    for k,key in data['keys'].items():
        assert report['totals'][key]['success']==data['successes'][k]
    return dict(**data,source=f.name,sha=hashlib.sha256(before).hexdigest(),slots=37530,stage=stage)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(compute(Path(sys.argv[1]),sys.argv[2]),indent=2,allow_nan=False))
