"""Paired clock-by-cause contrasts. One family per inference setting."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from four_panel import ARMS,collect,AGES,f
from seven_stats import draw_by_task
from probe_stats import intervals

PAIRS=(('X4','F'),('X4','XR'),('X4','DR'),('F','DR'),('XR','DR'))
SEED=105408


def effects(a):
    assert a.ndim in (3,4) and a.shape[-3:]==(2,4,2)
    values={}
    for label,q in [('at86',a[...,0,:,:]),('at88',a[...,1,:,:]),('mean',a.mean(axis=-3))]:
        for i,p in enumerate(('success','fewer_force')):
            v=dict(zip(ARMS,np.moveaxis(q[...,i],-1,0),strict=True))
            pairs={m+'_'+n:v[m]-v[n] for m,n in PAIRS}
            pairs['interaction']=pairs['X4_F']-pairs['XR_DR']
            np.testing.assert_allclose(pairs['interaction'],pairs['X4_XR']-pairs['F_DR'],atol=1.e-12)
            values.update({label+'_'+p+'_'+k:w for k,w in pairs.items()})
    return values


def compare(x,slots,reps=5000):
    assert x.shape[0]==2 and x.shape[1:]==(4,*slots.shape) and slots.shape[:2]==(5,5)
    assert x.dtype.kind in 'ui' and x.max()<6 and x.min()>=0
    seed=SEED
    # Outer dimensions bank, task, trial. Last dimensions time, arm, outcome.
    z=x.transpose(2,3,4,0,1)
    y=np.stack([z==0,~np.isin(z,(1,2,3))],axis=-1)
    a=y.mean((0,1,2))*100
    point=effects(a)
    d=draw_by_task(y.reshape(*slots.shape,-1),slots,reps,seed).mean(0)
    boot=effects(d.reshape(reps,*a.shape))
    assert len(point)==36
    result=intervals(point,boot,tuple(point))
    def higher(k):
        q=result['items']['mean_success_'+k]['joint']
        return q is not None and q[0]>0
    return dict(**result,seed=seed,draws=reps,trials=slots.size,
                beats_both=higher('X4_F') and higher('X4_XR'),
                superadditive=higher('interaction'))


def native(root):
    rows=[]
    idx=None
    files={}
    for age in AGES:
        item,x,slots=collect(root,age)
        path=Path('fourPoint'+str(age)+'.json')
        assert json.loads(json.dumps(item))==f.report(path.name)
        files[path.name]=f.digest(path)
        if idx is not None:
            np.testing.assert_array_equal(idx,slots)
        idx=slots
        rows.append(x)
    return dict(files=files,**compare(np.stack(rows),idx))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(native(Path(sys.argv[1])),indent=2,allow_nan=False))
