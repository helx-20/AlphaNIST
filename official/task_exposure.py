"""Measure task mixture and pre-update squared return residuals on actual rollouts."""
from pathlib import Path
import json
import sys

import numpy as np
import torch

from advantage_check import sha_file
from advantage_trace import FIELDS
from five import TASKS
from search_trial import Trial,ONLINE
from state_risk import digest,load


MEASURES=('steps','weight','coefficient','residual_square','weighted_residual_square',
          'absolute_advantage','weighted_absolute_advantage')


def account(cells,rows,data,block=16):
    """Join each training step to one launch. A final reset may have no steps."""
    updates,d,span,lanes=data.shape
    assert d==3 and data.dtype==np.float32 and rows.dtype==np.int32
    ticks=span*updates
    end,lane,slot,length,result,bits,ticket=rows.T
    first=end-length
    assert (first>=0).all() and (length>=0).all() and (end<=ticks).all()
    assert ((slot>=0)&(slot<len(cells))&(lane>=0)&(lane<lanes)).all()
    assert np.all((length>0)|(end==ticks))
    assert (end[result==0]==ticks).all()
    order=np.lexsort((end,first,lane))
    x=lane[order]
    assert np.array_equal(x[first[order]==0],np.arange(lanes))
    assert np.array_equal(end[order][np.r_[x[:-1]!=x[1:],True]],np.full(lanes,ticks))
    prev=np.where(x==np.roll(x,1),np.roll(end[order],1),0)
    prev[0]=0
    np.testing.assert_array_equal(first[order],prev)
    assert int(length.sum())==ticks*lanes
    slot_task=cells.astype(np.int64)%5
    task=slot_task[slot]
    mass=bits.view(np.float32)
    assert (np.isfinite(mass)&(mass>0)).all()
    # Track each lane's most recent launch in time order. Carry the last ID across chunks.
    fired=np.argsort(first,kind='stable')
    when=first[fired]
    last=np.zeros(lanes,dtype=np.int32)
    out=np.zeros((len(MEASURES),5),dtype=np.float64)
    for a in range(0,updates,block):
        b=min(a+block,updates)
        lo,hi=np.searchsorted(when,[a*span,b*span])
        current=fired[lo:hi]
        idx=np.zeros(((b-a)*span,lanes),dtype=np.int32)
        idx[0]=last
        idx[first[current]-a*span,lane[current]]=np.arange(lo+1,hi+1)
        np.maximum.accumulate(idx,axis=0,out=idx)
        assert (idx>0).all()
        last=idx[-1].copy()
        issued=fired[idx-1]
        raw,adv,ratio=(data[a:b,k].reshape(b-a,-1).astype(np.float64) for k in range(3))
        assert np.isfinite(raw).all() and np.isfinite(adv).all()
        np.testing.assert_array_equal(ratio.ravel(),mass[issued].ravel())
        coef=(ratio*(span*lanes/ratio.sum(1,keepdims=True))).astype(np.float32).astype(np.float64)
        group=task[issued].ravel()
        for i,v in enumerate((None,ratio,coef,raw**2,coef*raw**2,abs(adv),coef*abs(adv))):
            out[i]+=np.bincount(group,None if v is None else v.ravel(),minlength=5)
    np.testing.assert_array_equal(out[0],np.bincount(task,length,minlength=5))
    np.testing.assert_allclose(out[1],np.bincount(task,mass.astype(np.float64)*length,minlength=5),
                               rtol=1e-10,atol=1e-8)
    np.testing.assert_allclose(out[2].sum(),ticks*lanes,rtol=1.e-7)
    return out


def run(root,trial,proof):
    assert trial.name in ONLINE and not trial.offset
    log=Path(trial.stem+'.log')
    path=Path(trial.stem+'.json')
    detail=json.loads(path.read_text())
    comp=json.loads(proof.read_text())
    assert detail['stem']==comp['name']==trial.stem and comp['proof']==digest(path)
    assert comp['model']==detail['model']['sha'] and detail['log']==digest(log)
    assert detail['solver_faults']==0
    worker=[]
    folder=trial.folder(root)
    for seed,r,c in zip(trial.seeds,detail['ranks'],comp['sources'],strict=True):
        record=folder/f'control-{seed}.pt'
        trace=folder/f'advantages-{seed}.pt'
        assert digest(record)==r['record'] and sha_file(trace)==c['trace']
        a=load(record)
        b=load(trace)
        assert r['seed']==c['seed']==a['seed']==b['seed']==seed
        assert b['name']==trial.stem and b['fields']==list(FIELDS)
        assert b['data'].shape==(trial.updates,3,32,4096)
        v=account(a['slots']['cells'].numpy(),a['draw_summary']['rows'].numpy(),b['data'].numpy())
        worker.append(v)
        del a,b
    totals=np.sum(worker,axis=0)
    np.testing.assert_array_equal(totals[0],np.asarray(detail['by_task'])[:,0])
    assert int(totals[0].sum())==detail['total']['steps']
    assert (totals.sum(1)>0).all()
    shares=totals/totals.sum(1,keepdims=True)
    return dict(name=trial.stem,tasks=list(TASKS),training=digest(path),audit=digest(proof),
                totals=dict(zip(MEASURES,totals.tolist(),strict=True)),
                shares=dict(zip(MEASURES,shares.tolist(),strict=True)))


if __name__=='__main__':
    assert len(sys.argv)==6
    torch.set_num_threads(1)
    trial=Trial(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
    print(json.dumps(run(Path(sys.argv[1]),trial,Path(sys.argv[5])),indent=2,allow_nan=False))
