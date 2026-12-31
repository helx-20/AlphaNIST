"""One paired family of 30 contrasts. Reuse the two early panels only for change estimates."""
import sys,json
from pathlib import Path
import numpy as np
import torch
import flex_panel as old
from contact_late_panel import f,collect,ARMS,AGES
from seven_stats import draw_by_task
from probe_stats import intervals

PAIRS=(('XA','A'),('XR','DR'),('XA','XR'),('A','DR'))
SEED=105892


def effects(a):
    assert a.ndim in (3,4) and a.shape[-3:]==(7,4,2)
    first=a[...,:2,:,:].mean(-3)
    late=a[...,2:6,:,:].mean(-3)
    rows={}
    for time,rate in [('late',late),('change',late-first),('six',a[...,-1,:,:])]:
        for j,measure in enumerate(('success','fewer_force')):
            v=dict(zip(ARMS,np.moveaxis(rate[...,j],-1,0),strict=True))
            x={m+'_'+n:v[m]-v[n] for m,n in PAIRS}
            x['interaction']=x['XA_A']-x['XR_DR']
            np.testing.assert_allclose(x['interaction'],x['XA_XR']-x['A_DR'],atol=1e-11)
            rows.update({time+'_'+measure+'_'+k:w for k,w in x.items()})
    return rows


def compare(cells,slots,reps=5000):
    assert cells.shape==(7,4,*slots.shape) and slots.shape[:2]==(5,5)
    assert cells.dtype.kind in 'iu' and cells.min()>=0 and cells.max()<6
    x=cells.transpose(2,3,4,0,1)
    y=np.stack([x==0,~np.isin(x,(1,2,3))],axis=-1)
    obs=y.mean((0,1,2))*100
    point=effects(obs)
    sampled=draw_by_task(y.reshape(*slots.shape,-1),slots,reps,SEED).mean(0)
    boot=effects(sampled.reshape(reps,*obs.shape))
    assert len(point)==30
    stats=intervals(point,boot,tuple(point))
    def lower(k):
        z=stats['items'][k]['joint']
        return z is not None and z[0]>0
    more=lower('late_success_XA_A')
    return dict(**stats,seed=SEED,draws=reps,trials=slots.size,
                sustained=more,both=more and lower('late_fewer_force_XA_A'),
                growing=more and lower('change_success_XA_A'))


def review(root):
    rows=[]
    idx=None
    files={}
    for a in (86,88,*AGES,'six'):
        if a in old.AGES:
            d,x,slots=old.collect(root,a)
            x=x[[old.ARMS.index(m) for m in ARMS]]
            key=f'flexPoint{a}.json'
        else:
            d,x,slots=collect(root,92 if a=='six' else a,a=='six')
            key=f'latePoint{a}.json'
        assert f.report(key)==json.loads(json.dumps(d))
        files[key]=f.digest(Path(key))
        if idx is not None:
            np.testing.assert_array_equal(slots,idx)
        idx=slots
        rows.append(x)
    return dict(files=files,**compare(np.stack(rows),idx))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(review(Path(sys.argv[1])),indent=2,allow_nan=False))
