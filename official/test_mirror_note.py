"""Build synthetic 288-batch evidence, perturb one item at a time and optionally retest real receipts."""
from pathlib import Path
import json
import sys
from copy import deepcopy
from contextlib import redirect_stdout
from io import StringIO
import numpy as np
from mirror_stats import vector,aggregate,inference
from test_mirror_stats import synthetic
import mirror_note as m


def example():
    g=np.random.default_rng(761713)
    units=[]
    rows=[]
    for _,begin in m.FORMAL:
        for i in range(begin,begin+96):
            for j in (0,1):
                r=synthetic(g)
                n=len(r['steps'])
                t=r['steps']
                sync=t.min(1).sum()
                signals=r['moments']
                signals.fill(0)
                signals[[0,4,5,6]]=sync
                signals[7]=-sync
                signals[11::2]=t.sum(0)[:,None]
                units.append(r)
                row=dict(index=i,rank=j,initial=len(units),file=len(units)*2,rng=len(units)*3,
                         new=r['denominator'],draws=130,quota=n,union=n,reference=int(r['base'][0]),
                         lengths=t.sum(0).tolist(),common=int(t[:,:2].min(1).sum()),counts=[n]*3)
                rows.append(row)
    data=np.array([vector(q) for q in units]).reshape(288,2,14).sum(1)
    return dict(mode='formal',count=288,version=m.CODE,decision=m.PIN,head=m.FITTED,early=8,
                source='new8',refit=m.LOG,holdout=m.HOLD,reference_window=[m.FIRST,m.STOP],
                checks=len(m.CHECK),center=dict(sha=m.CENTER),times=list(m.CLOCK),window=[m.FIRST,m.STOP],
                horizon=m.END,arms=m.NAMES,policy=m.POLICY,risk=m.RISK,table=m.LAW,fit=m.FIT_LOG,
                pin=m.POLICY_PIN,prior=m.PRIOR,nets=m.NETS,max_copy=0.,max_forecast=0.,max_rounding=1.e-6,
                proofs=[],max_gap=None,measure=data.tolist(),detail=aggregate(units),records=rows,
                stats=inference(data.reshape(3,96,14)))


def perturb(x):
    m.verify(x)
    def trial(y):
        try:
            m.verify(y)
        except (ValueError,AssertionError):
            return
        raise AssertionError('invalid three-path evidence accepted')
    keys=[('version',),('records',2,'common'),('records',2,'quota'),
          ('records',3,'counts',2),('records',1,'lengths',0),('records',1,'index'),
          ('detail','cross',2,1,1),('detail','task_outcomes',1,1,1),
          ('detail','task_inputs',1,2,1),('detail','band_inputs',1,1,1),
          ('detail','per_task',1,1,1),('detail','credit',1,1,1),
          ('detail','moments',7,0),('detail','synchronous',7,0),('detail','means',1,0),
          ('detail','seconds',0,1),('measure',2,8),('measure',2,5),('measure',2,2),
          ('measure',2,13)]
    if x['mode']=='pilot':
        keys+=[('max_gap',),('proofs',0,'index')]
    else:
        keys+=[('stats','critical'),('stats','scales','adam','difference','joint',1)]
    for path in keys:
        y=deepcopy(x)
        a=y
        for k in path[:-1]:
            a=a[k]
        d=path[-1]
        a[d]=a[d]+'bad' if isinstance(a[d],str) else a[d]+(999 if d=='index' else 1)
        trial(y)
    return len(keys)


def run(directory=None):
    x=example()
    n=perturb(x)
    if directory:
        p=json.loads((directory/'mirror76pilot.json').read_bytes())
        n+=perturb(p)
        f=StringIO()
        with redirect_stdout(f):
            m.render(x,p)
        assert '288 个双卡批' in f.getvalue() and '额外' in f.getvalue()
    print('MIRROR_NOTE_OK',n)


if __name__=='__main__':
    run(Path(sys.argv[1]) if len(sys.argv)>1 else None)
