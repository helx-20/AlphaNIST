"""Two paired training starts, no joint resampling across distinct initial states."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from center_path_panel import inspect,bound,AGES,ARMS
from seven_stats import draw_by_task
from probe_stats import intervals

SEED=118864
MEASURES=('success87','success88','success','safety','timeout')
CONTRASTS=('WM_WW','RM_RW','pooled','interaction')
assert tuple(ARMS)==('WW','WM','RW','RM') and AGES==(87,88)


def contrast(x):
    assert x.ndim in (1,2) and x.shape[-1]==24 and np.isfinite(x).all()
    y=x.reshape(*x.shape[:-1],2,4,3)
    clean=y[...,0]
    d={}
    for a,k in zip((clean[...,0,:],clean[...,1,:],clean.mean(-2),-y[...,1].mean(-2),-y[...,2].mean(-2)),
                   MEASURES,strict=True):
        u=a[...,1]-a[...,0]
        v=a[...,3]-a[...,2]
        for m,w in zip(CONTRASTS,(u,v,(u+v)/2,u-v),strict=True):
            d[k+'_'+m]=w
    for m in CONTRASTS:
        np.testing.assert_allclose(d['success_'+m],d['safety_'+m]+d['timeout_'+m],atol=1.e-10)
    return d


def analyze(y,slots,reps=5000):
    assert y.shape==(*slots.shape,2,4) and slots.shape[:2]==(5,5) and np.isin(y,[0,1,2]).all()
    matrix=(y[...,None]==np.arange(3)).reshape(*slots.shape,24)
    counts=matrix.sum((0,1,2)).reshape(2,4,3)
    assert (counts.sum(-1)==slots.size).all()
    point=contrast(counts.ravel()*(100./slots.size))
    boot=contrast(draw_by_task(matrix,slots,reps,SEED).mean(0))
    stats=intervals(point,boot,tuple(point))
    assert stats['family']==20
    wins={}
    for a,z in zip(AGES,np.moveaxis(y,-2,0),strict=True):
        for j,k in enumerate(CONTRASTS[:2]):
            base,new=z[...,2*j],z[...,2*j+1]
            wins[str(a)+'_'+k]=[int(((base!=0)&(new==0)).sum()),int(((base==0)&(new!=0)).sum())]
            np.testing.assert_allclose(np.subtract(*wins[str(a)+'_'+k])*100/slots.size,
                                       point['success'+str(a)+'_'+k],atol=1.e-11)
    def passed(k):
        return stats['items']['success_'+k]['direction']=='positive'
    main=passed('WM_WW')
    return dict(**stats,seed=SEED,reps=reps,trials=slots.size,arms=list(ARMS),ages=AGES,
                slots=sum(len(np.unique(z)) for r in slots for z in r),counts=counts.tolist(),wins=wins,
                main=main,both=main and passed('RM_RW'))


def read(root):
    files={}
    rows=[]
    slots=None
    for a in AGES:
        name=Path(f'centerPath{a}.json')
        d,x,v=inspect(root,a)
        assert bound(name,files)==json.loads(json.dumps(d,allow_nan=False))
        if slots is not None:
            np.testing.assert_array_equal(slots,v)
            for m in ARMS:
                first=prev['training'][prev['codes'][m]]
                last=d['training'][d['codes'][m]]
                for field in ('pilot','parent','code','receipt','initial','first'):
                    assert first[field]==last[field]
        prev=d
        slots=v
        rows.append(np.stack([x[m]['safety'].astype(np.int8)+2*x[m]['timeout'] for m in ARMS],-1))
    return dict(files=files,**analyze(np.stack(rows,-2),slots))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(read(Path(sys.argv[1])),indent=2,allow_nan=False))
