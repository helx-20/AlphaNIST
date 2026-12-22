"""Reconcile the locked screen, restart checks and paired 5,000-update continuations."""
from pathlib import Path
import json
import sys

from extension_source import selected
from light_report import STEPS
from light_training import aggregate,pair
from search_trial import Trial
from search_training import run as audit
from state_risk import digest,load


def check(root,stamp):
    screen=selected(root,stamp)
    records={}
    for method in ('ordinary',screen['nomination']):
        t=Trial(method,974,36,1000)
        p=screen['training'][method]
        result=audit(root,t)
        assert p['model']['sha']==result['start'] and result['total']['steps']==36*STEPS
        assert [r['seed'] for r in result['ranks']]==list(t.seeds)
        for a,b in zip(p['ranks'],result['ranks'],strict=True):
            assert a['bank']==b['bank'] and a['material']==b['material']
            assert a['initial']!=b['initial']
        records[method]=result
    pair(*records.values(),offset=1000)
    return dict(passed=True,lock=stamp,records=records)


def blocks(root,r):
    parts=[]
    for j,rank in enumerate(r['ranks']):
        p=root/'search'/r['stem']/f"coverage-{r['arm']}-{rank['seed']}.pt"
        assert rank['seed']==66+j+(2 if r['updates']==5000 else 0)
        assert digest(p)==rank['coverage']
        parts.append(load(p)['rows'].numpy())
    return parts


def combine(left,right,parts):
    assert left['updates']==1000 and right['updates']==5000
    assert left['name']==right['name'] and left['model']['sha']==right['start']
    assert left['entropy']==right['entropy']==0.
    assert [v['material'] for v in left['ranks']]==[v['material'] for v in right['ranks']]
    assert not any(a['initial']==b['initial'] for a,b in zip(left['ranks'],right['ranks'],strict=True))
    rows=left['trace']+right['trace']
    assert [row['updates'] for row in rows]==list(range(200,6001,200))
    assert len(set(row['sha'] for row in rows))==30
    segments=[left,right]
    result=aggregate(segments,parts)
    steps=result['total']['steps']
    assert steps==6000*STEPS==sum(row['actions'] for row in rows)
    over=left['over_cap']+right['over_cap']
    assert over==sum(row['over_cap'] for row in rows)
    return dict(**result,over_cap=over,over_fraction=over/steps,
                trace=rows,intervals=left['intervals']+right['intervals'],stage=right)


def run(root,stamp):
    screen=selected(root,stamp)
    smoke=check(root,stamp)
    result={}
    for m,sm in smoke['records'].items():
        left=screen['training'][m]
        right=audit(root,Trial(m,68,5000,1000))
        assert right['start']==sm['start'] and right['initial_lr']==sm['initial_lr']
        assert all(r['initial']!=s['initial'] for r,s in zip(right['ranks'],sm['ranks'],strict=True))
        result[m]=combine(left,right,[blocks(root,left),blocks(root,right)])
    pair(*(r['stage'] for r in result.values()),offset=1000)
    pair(screen['training']['ordinary'],screen['training'][screen['nomination']],offset=0)
    return dict(lock=stamp,method=screen['nomination'],bank=screen['evaluation']['bank'],
                smoke=smoke,training=result)


if __name__=='__main__':
    assert len(sys.argv)==4 and sys.argv[3] in ('check','run')
    fn=check if sys.argv[3]=='check' else run
    print(json.dumps(fn(Path(sys.argv[1]),sys.argv[2]),allow_nan=False,indent=2))
