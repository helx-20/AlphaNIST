"""Paired clock-by-cause contrasts. Two registered checkpoints and their average."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from flex_panel import ARMS,collect,AGES,f
from seven_stats import draw_by_task
from probe_stats import intervals

PAIRS=(('XA','A'),('XA','X4'),('XA','XR'),('X4','XR'),('A','F'),('F','DR'),('A','DR'),('XR','DR'),('X4','F'))
SEED=105624


def effects(a):
    assert a.ndim in (3,4) and a.shape[-3:]==(2,6,2)
    values={}
    for label,q in [('at86',a[...,0,:,:]),('at88',a[...,1,:,:]),('mean',a.mean(axis=-3))]:
        for i,p in enumerate(('success','fewer_force')):
            v=dict(zip(ARMS,np.moveaxis(q[...,i],-1,0),strict=True))
            pairs={m+'_'+n:v[m]-v[n] for m,n in PAIRS}
            pairs['adapt']=pairs['XA_X4']-pairs['A_F']
            pairs['both']=pairs['XA_XR']-pairs['A_DR']
            pairs['early']=pairs['X4_XR']-pairs['F_DR']
            np.testing.assert_allclose(pairs['both'],pairs['adapt']+pairs['early'],atol=1e-11)
            np.testing.assert_allclose(pairs['adapt'],pairs['XA_A']-pairs['X4_F'],atol=1e-11)
            np.testing.assert_allclose(pairs['both'],pairs['XA_A']-pairs['XR_DR'],atol=1e-11)
            values.update({label+'_'+p+'_'+k:w for k,w in pairs.items()})
    return values


def compare(x,slots,reps=5000):
    assert x.shape[0]==2 and x.shape[1:]==(6,*slots.shape) and slots.shape[:2]==(5,5)
    assert x.dtype.kind in 'ui' and x.max()<6 and x.min()>=0
    seed=SEED
    # Outer dimensions bank, task, trial. Last dimensions time, arm, outcome.
    z=x.transpose(2,3,4,0,1)
    y=np.stack([z==0,~np.isin(z,(1,2,3))],axis=-1)
    a=y.mean((0,1,2))*100
    point=effects(a)
    d=draw_by_task(y.reshape(*slots.shape,-1),slots,reps,seed).mean(0)
    boot=effects(d.reshape(reps,*a.shape))
    assert len(point)==72
    result=intervals(point,boot,tuple(point))
    def higher(k):
        q=result['items']['mean_success_'+k]['joint']
        return q is not None and q[0]>0
    return dict(**result,seed=seed,draws=reps,trials=slots.size,
                beats_three=all(higher(c) for c in ('XA_A','XA_X4','XA_XR')))


def native(root):
    rows=[]
    idx=None
    files={}
    for age in AGES:
        item,x,slots=collect(root,age)
        path=Path('flexPoint'+str(age)+'.json')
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
