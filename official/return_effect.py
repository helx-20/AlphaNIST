"""Post hoc joint test of restart arm differences and changes vs the corresponding fresh starts."""
from pathlib import Path
import json,sys
import torch
import numpy as np
from return_compare import SEED,AGES,CODES,ARMS,collect,digest,native,draw_by_task
from dense_scale_panel import inspect,CELLS,START
from probe_stats import intervals

PAIRS=(('MR','DR'),('MR','PR'),('DR','PR'))
LEVELS=('mean','end','scaled','change')
assert CODES==('P','M','D','PR','MR','DR') and tuple(CELLS.values())==tuple(ARMS)


def contrasts(x):
    """First four panels are native 85..88, fifth is the separate 0.6 schedule at 88."""
    assert x.shape[-1]==30 and np.isfinite(x).all()
    y=x.reshape(*x.shape[:-1],5,6)
    z=y[...,:4,:].mean(-2),y[...,3,:],y[...,4,:],y[...,4,:]-y[...,3,:]
    out={}
    for label,t in zip(LEVELS,z,strict=True):
        for left,right in PAIRS:
            i,j=CODES.index(left),CODES.index(right)
            direct=t[...,i]-t[...,j]
            cross=(t[...,i]-t[...,i-3])-(t[...,j]-t[...,j-3])
            np.testing.assert_allclose(cross,direct-(t[...,i-3]-t[...,j-3]),atol=1.e-9,rtol=0)
            out[f'{label}_{left}_{right}']=direct
            out[f'{label}_{left}_{right}_effect']=cross
    for k in list(out):
        if k.startswith('change_'):
            suffix=k[7:]
            np.testing.assert_allclose(out[k],out['scaled_'+suffix]-out['end_'+suffix],atol=1.e-9,rtol=0)
    assert len(out)==24
    return out


def analyze(y,slots,n=5000):
    assert y.dtype.kind in 'iu' and np.isin(y,[0,1,2]).all()
    assert y.shape==(*slots.shape,30) and slots.shape[:2]==(5,5)
    counts=np.stack([(y==k).sum((0,2)) for k in range(3)])
    assert (counts.sum(0)==slots.size//5).all()
    cols=[contrasts(a.astype(float)) for a in counts]
    pt=contrasts(counts[0].sum(0)*(100./slots.size))
    boots=contrasts(draw_by_task(y==0,slots,n).mean(0))
    stats=intervals(pt,boots,tuple(pt))
    for name,row in stats['items'].items():
        parts=np.stack([u[name] for u in cols])
        np.testing.assert_allclose(parts.sum(0),0.,atol=1.e-9,rtol=0)
        np.testing.assert_allclose(row['pp'],100*parts[0].sum()/slots.size,atol=1.e-9,rtol=0)
        row['by_task']=parts.tolist()
    return dict(**stats,seed=SEED,draws=n,trials=slots.size,
                slots=int(sum(len(np.unique(j)) for k in slots for j in k)),
                order=[(a,m) for a in (*AGES,'six') for m in CODES],counts=counts.tolist())


def run(root):
    files={}
    def check(filename,report):
        f=Path(filename)
        assert f.read_bytes()==(native.HERE/f.name).read_bytes()
        assert json.loads(f.read_bytes())==json.loads(json.dumps(report,allow_nan=False))
        files[f.name]=digest(f)

    cols=[]
    base=None
    for a in (*AGES,'six'):
        if a=='six':
            r,p,key=inspect(root,'all',True)
            assert list(p)==[START,*CELLS] and r['scale']==.6
            check('denseScaleCheck97all.json',r)
            names=list(CELLS)
        else:
            r,p,key=collect(root,a)
            check(f'returnPoint{a}.json',r)
            names=CODES
        signatures=[tuple(u[k] for k in ('seed','bank','initial','slots')) for u in r['records']]
        if base is None:
            base=key,signatures,r['tasks']
        np.testing.assert_array_equal(key,base[0])
        assert signatures==base[1] and r['tasks']==base[2] and r['trials']==key.size==102400
        for k in names:
            v=p[k]
            y=v['safety'].astype(np.int8)+2*v['timeout'].astype(np.int8)
            np.testing.assert_array_equal(y==0,v['clean'])
            cols.append(y)
    res=analyze(np.stack(cols,-1),base[0])
    assert res['slots']==37530
    return dict(**res,tasks=base[2],inputs=files)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
