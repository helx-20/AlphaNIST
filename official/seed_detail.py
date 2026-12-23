"""Descriptive evidence for each locked pair. It never selects or releases a policy."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

from five_banks import BANKS
from fixed_five import SEEDS,STAMP,TASKS,verify
from long_panel import indicators
from search_scoring import batch,contrasts,expected
from seed_jobs import key,select
from seed_score import effects
from seed_selection import locked
from slowdown import outcomes,transition
from state_risk import digest,load


FIELDS=('clean','safety','timeout','by100')
ARMS=('c1','m1','c2','m2')


def evidence(panel,slots,primary,reps=5000):
    """Bootstrap both pairs together. Check against the primary, not a new gate."""
    assert set(panel)==set(ARMS)
    data={name:indicators(*pair) for name,pair in panel.items()}
    assert primary['bootstrap']==reps
    assert primary==effects({k:v['clean'] for k,v in data.items()},slots,reps=reps)
    totals={k:{f:int(v[f].sum()) for f in FIELDS} for k,v in data.items()}
    shifts=[]
    for i in (1,2):
        row=transition(panel[f'c{i}'][0],panel[f'm{i}'][0])
        p=primary['pairs'][i-1]
        assert row[1][0]+row[2][0]==p['wins'] and sum(row[0][1:])==p['losses']
        shifts.append(row)
    out={}
    signs={}
    for f in FIELDS:
        delta=[data[f'm{i}'][f].astype(np.int8)-data[f'c{i}'][f].astype(np.int8) for i in (1,2)]
        total=delta[0]+delta[1]
        matrix=np.stack([*delta,total*.5],axis=-1)
        z=contrasts(matrix,slots,['first','second','pooled'],reps=reps)
        nets=[int(d.sum()) for d in delta]
        assert all(n==totals[f'm{i}'][f]-totals[f'c{i}'][f] for i,n in enumerate(nets,1))
        assert abs(z['pooled']['macro']['pp']-100*sum(nets)/(2*slots.size))<1.e-10
        if f=='clean':
            assert z==primary['contrasts'] and sum(nets)==primary['net']
        motion=np.bincount(((delta[0]+1)*3+delta[1]+1).ravel(),minlength=9).reshape(3,3)
        assert int(motion.sum())==slots.size
        assert [int(motion[2].sum()-motion[0].sum()),int(motion[:,2].sum()-motion[:,0].sum())]==nets
        signs[f]=motion.tolist()
        out[f]=dict(per_pair=nets,net=sum(nets),by_task=total.sum((0,2)).tolist(),
                    by_bank=total.sum((1,2)).tolist(),contrasts=z)
    for k in ('per_pair','by_task','by_bank'):
        assert not np.sum([out[f][k] for f in FIELDS[:3]],axis=0).any()
    return dict(counts=totals,transition=shifts,classes=list(FIELDS[:3]),delta=out,
                sign_order=[-1,0,1],lane_signs=signs)


def training(record):
    total=record['total']
    assert record['solver_faults']==record['entropy']==0
    assert record['updates']==1000 and total['steps']==262144000
    assert total['safety']+total['timeout']==total['failed']
    rate=10000.*total['failed']/total['steps']
    assert abs(rate-total['failed_per_10k'])<1.e-12
    return dict(steps=total['steps'],completed=total['done'],raw_failure=total['failed'],
                safety=total['safety'],timeout=total['timeout'],per10k=rate,
                copies=record['prefix_copies'],root_ess=record['failure_root_ess'])


def run(root,phase,stamp):
    assert phase in (1,2)
    p=Path(f'seedReview{phase}.json')
    assert digest(p)==stamp
    report=json.loads(p.read_bytes())
    verify(report)
    assert report['phase']==phase
    ledger=locked(Path('seedLock53.json'),report['selection'])
    recipe,sha,jobs=select(ledger,phase)
    assert report['recipe']==recipe and report['commit']==sha and report['winner']==ledger['winner']
    assert list(jobs)==report['order']==list(ARMS)
    train={}
    for k,t in jobs.items():
        rec=report['training'][k]
        q=Path(t.stem+'.json')
        assert digest(q)==rec['training'] and digest(q.with_suffix('.log'))==rec['log']
        r=json.loads(q.read_bytes())
        assert rec['stem']==r['stem']==t.stem and rec['name']==t.name
        assert rec['model']['sha']==r['model']['sha']==report['totals'][k]['sha']
        assert rec['total']==r['total']
        train[k]=training(rec)
    arrays={m:[] for m in ARMS}
    indexes=[]
    for seed,entry in zip(SEEDS,report['records'],strict=True):
        bank=root/'fiveBanks'/str(seed)/'bank.pt'
        assert entry['seed']==seed and entry['bank']==digest(bank)==BANKS[seed]
        cells=load(bank)['cells'].long()
        ids=[expected(cells,seed+j) for j in range(8)]
        indexes.append(batch(ids))
        for arm,t in jobs.items():
            raw=Path('fiveBanks')/str(seed)/(key(t)+'.json')
            detail=entry['models'][arm]
            assert digest(raw)==detail['record']
            d=json.loads(raw.read_bytes())
            assert d['bank']==entry['bank'] and d['horizon_steps']==375 and d['quick_per_task']==4096
            rows=d['trials']
            assert len(rows)==8 and [r['slots'] for r in rows]==ids
            assert [r['initial'] for r in rows]==entry['initial']
            for j,r in enumerate(rows):
                assert r['seed']==seed+j and r['lane']==list(range(2560)) and r['factor']==.9
                assert r['excluded']==0 and r['model']=='model_54000.pt'
                assert r['sha']==detail['sha']==report['totals'][arm]['sha']
                assert r['task']==[r['names'].index(x) for x in TASKS for _ in range(512)]
                assert r['tag']==(cells[torch.tensor(ids[j])]//5).tolist()
            length=np.array([r['length'] for r in rows])
            y,_=outcomes(np.array([r['outcome'] for r in rows]),length)
            y,length=batch(y),batch(length)
            for i,k in enumerate(('by_task','safety','timeout')):
                assert (y==i).sum(1).tolist()==detail[k]
            assert ((y==0)&(length<=100)).sum(1).tolist()==detail['completed_by']['100']
            arrays[arm].append(np.stack([y,length]))
    slots=np.stack(indexes)
    assert sum(len(np.unique(x)) for b in slots for x in b)==37530
    panel={k:np.stack(v,axis=1) for k,v in arrays.items()}
    primary=report['effects']
    for k,(y,_) in panel.items():
        t=report['totals'][k]
        assert int((y==0).sum())==t['success']
        for i,label in enumerate(('by_task','safety','timeout')):
            assert (y==i).sum((0,2)).tolist()==t[label]
    return dict(phase=phase,source=stamp,selection=report['selection'],winner=report['winner'],
                manifest=STAMP,banks=list(SEEDS),tasks=list(TASKS),trials_per_pair=slots.size,
                training=train,**evidence(panel,slots,primary))


if __name__=='__main__':
    assert len(sys.argv)==4
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3]),indent=2,allow_nan=False))
