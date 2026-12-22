"""Diagnostic comparison to the same host's original reset sampler. No selection."""
import json
from pathlib import Path
import sys

import numpy as np

from five import TASKS
from memory_study import CONFIG,SLATE
from search_scoring import batch,contrasts,SCREEN
from search_trial import START
from state_risk import digest

SOURCES={
    'parallelStudy':'aa89f0bd7ffe8db842b88e4a51448f2371a14968f912a3c8c3856a481e7fc0b1',
    'memoryStudy':'28e136c7d24e8ac87d711505073e7c71a2f0e69ec55bed7dace6e0f94b091fd2'}


def outcomes(folder,study,m):
    report=study['evaluation']
    target=report['models'][m]
    train=study['training'][m]
    assert study['start']==START and train['model']['sha']==target['sha']
    assert train['total']['steps']==262144000 and not train['solver_faults']
    assert train['entropy']==0 and train['updates']==1000
    assert [r['seed'] for r in train['ranks']]==[66,67]
    path=folder/(train['stem']+'.json')
    assert digest(path)==target['record']
    f=json.loads(path.read_text())
    assert f['bank']==report['bank']==SCREEN
    rows=f['trials']
    assert [r['initial'] for r in rows]==report['initial'] and len(rows)==8
    assert [r['seed'] for r in rows]==list(range(8741,8749))
    for r in rows:
        assert r['sha']==target['sha'] and not r['excluded'] and r['factor']==.9
        assert r['lane']==list(range(2560))
    flags=np.asarray([r['outcome'] for r in rows])
    assert flags.shape==(8,2560,5) and np.isin(flags,[0,1]).all()
    unsafe=flags[:,:,:3].any(2)
    ok=~unsafe&(flags[:,:,3]==1)
    late=~unsafe&~ok
    assert (flags[:,:,4][late]==1).all()
    states=np.stack([batch(x) for x in (ok,unsafe,late)],axis=-1).astype(np.int8)
    assert states.sum(1).T.tolist()==[target[k] for k in ['by_task','safety','timeout']]
    assert int(ok.sum())==target['success']
    ident=[(r['slots'],r['tag'],r['task'],r['names']) for r in rows]
    return states,ident


def paired(control,variants,slots,reps=5000):
    assert slots.shape==(5,4096)
    assert tuple(variants)==SLATE
    for x in (control,*variants.values()):
        assert x.shape==(*slots.shape,3) and np.isin(x,[0,1]).all()
        assert (x.sum(2)==1).all()
    delta={m:variants[m].astype(np.int8)-control.astype(np.int8) for m in SLATE}
    diff=np.stack([z[:,:,0] for z in delta.values()],axis=-1)
    stats=contrasts(diff[None],slots[None],list(SLATE),reps)
    for m,v in delta.items():
        d=stats[m]
        s=v.sum(1)
        assert (s.sum(1)==0).all()
        d.update(won=int((v[:,:,0]==1).sum()),lost=int((v[:,:,0]==-1).sum()),
                 net=int(s[:,0].sum()),net_by_task=s[:,0].tolist(),
                 safety_change=s[:,1].tolist(),timeout_change=s[:,2].tolist())
        assert d['won']-d['lost']==d['net']
        assert abs(d['macro']['pp']-d['net']*100./slots.size)<1e-12
    return stats


def run(review):
    def read(no,key):
        d=review/f'study{no}'
        path=d/(key+'.json')
        assert digest(path)==SOURCES[key]
        return d,json.loads(path.read_text())
    a,base=read(51,'parallelStudy')
    b,screen=read(54,'memoryStudy')
    assert screen['baseline']==SOURCES['parallelStudy'] and screen['selection_only']
    assert screen['order']==list(SLATE)
    assert screen['training']['ordinary']==base['training']['ordinary']
    assert screen['evaluation']['initial']==base['evaluation']['initial']
    ref=base['training']['history']
    rows,ident=outcomes(a,base,'history')
    variants={}
    for m in SLATE:
        assert screen['training'][m]['ranks']==ref['ranks']
        assert screen['training'][m]['initial_lr']==ref['initial_lr']
        x,ids=outcomes(b,screen,m)
        assert ids==ident
        variants[m]=x
    stats=paired(rows,variants,batch([x[0] for x in ident]))
    ref_count=base['evaluation']['models']['history']['success']
    ordinary=base['evaluation']['models']['ordinary']['success']
    for m,row in stats.items():
        assert row['net']==screen['net'][m]+ordinary-ref_count
    return dict(diagnostic_only=True,sources=SOURCES,tasks=list(TASKS),control='history',
                reference_success=ref_count,reference_minus_ordinary=ref_count-ordinary,
                trials=20480,seed=8741,replicates=5000,settings=CONFIG,paired=stats)


if __name__=='__main__':
    assert len(sys.argv)==2
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,indent=2))
