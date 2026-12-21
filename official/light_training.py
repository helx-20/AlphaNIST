"""Pair the two long training ledgers and validate every scheduled checkpoint."""
from pathlib import Path
import json
import sys
import numpy as np
import torch

from light_report import run as audit, STEPS, START, N, TWELFTHS, BUCKET, totals, summarize_bills
from light_curve import info
from state_risk import digest, load


def pair(ordinary,split,offset):
    """Match the reset design at the beginning of a segment."""
    assert ordinary['arm']=='control' and split['arm']=='tree'
    assert ordinary['model']['sha']!=split['model']['sha']
    assert ordinary['updates']==split['updates']
    for r in (ordinary,split):
        assert r['solver_faults']==0
        assert r['total']['steps']==STEPS*r['updates']
        assert r['model']['observations']==8388739072+STEPS*(offset+r['updates'])
        assert len(r['ranks'])==2
        assert r['twelfths']==list(TWELFTHS) and r['fields']==list(BUCKET)
    if offset==0:
        assert ordinary['start']==split['start']==START
        assert ordinary['initial_lr']==split['initial_lr']
    else:
        assert ordinary['start']!=split['start']
    for a,b in zip(ordinary['ranks'],split['ranks'],strict=True):
        for field in ('bank','material','initial','seed'):
            assert a[field]==b[field]
        assert 'forks' in b and 'forks' not in a


def aggregate(segments,records):
    """Root IDs are local to each rank and restart. Slot IDs persist."""
    assert segments and len(segments)==len(records)
    arm=segments[0]['arm']
    joint=[]
    interval=[]
    offset=0
    next_root=0
    hashes=None
    buckets=np.zeros((4,5,4),dtype=np.int64)
    for run,blocks in zip(segments,records,strict=True):
        keys=[r['bank'] for r in run['ranks']]
        if hashes is None:
            hashes=keys
        assert keys==hashes
        assert run['arm']==arm
        buckets+=np.asarray(run['bucket'],dtype=np.int64)
        n=run['updates']
        assert n%1000==0
        assert [x['end'] for x in run['intervals']]==list(range(offset+1000,offset+n+1,1000))
        interval.extend(run['intervals'])
        assert len(blocks)==2
        for i,raw in enumerate(blocks):
            a=raw.copy()
            assert a.ndim==2 and a.shape[1]==7 and np.isfinite(a).all()
            assert ((a[:,1]>=0)&(a[:,1]<n*32*N)&(a[:,1]%1==0)).all()
            assert ((a[:,2]>=0)&(a[:,2]<8192)&(a[:,2]%1==0)).all()
            a[:,1]+=next_root
            a[:,2]+=8192*i
            next_root+=n*32*N
            joint.append(a)
        offset+=n
    counts=totals(buckets)
    assert counts['steps']==STEPS*offset
    for k in ('steps','done','failed','safety','timeout'):
        assert counts[k]==sum(v['total'][k] for v in segments)==sum(v[k] for v in interval)
    assert sum(v['simultaneous'] for v in segments)==sum(v['simultaneous'] for v in interval)
    weights=summarize_bills(np.concatenate(joint,axis=0))
    for group,c in weights.items():
        for k in ('events','roots','mass','root_sq','leaf_sq'):
            a=sum(v['coefficients'][group][k] for v in segments)
            np.testing.assert_allclose(a,c[k],rtol=1.e-10)
    if arm=='control':
        assert not buckets[[0,1,3]].any() and counts['failed']==weights['any']['root_ess']
    raw=buckets.sum(1)
    levels=(np.asarray(TWELFTHS,dtype=np.float32)/12).astype(float)
    w=levels@raw
    return dict(updates=offset,total=counts,bucket=buckets.tolist(),twelfths=list(TWELFTHS),
                fields=list(BUCKET),weighted=dict(zip(BUCKET,w.tolist(),strict=True)),coefficients=weights)


def combine(root,curve):
    assert digest(root.parent/'validation8741/bank.pt')==curve['bank']
    n=len(curve['compared'])
    assert n>=6 and n%2==0
    assert len(curve['models'])==1+2*n and curve['models']['start']['telemetry']['sha']==START
    warm={arm:audit(root,arm,36) for arm in ('control','tree')}
    pair(warm['control'],warm['tree'],0)
    result={}
    for arm in warm:
        runs=[]
        blocks=[]
        for offset in [0,*range(6000,1000*n,2000)]:
            if offset:
                directory=root/f'longAfter{offset}'
                r=audit(root,arm,2000,offset)
                assert r['start']==runs[-1]['model']['sha']
            else:
                directory=root/'longRun'
                r=audit(root,arm,6000)
            for span in r['intervals']:
                i=span['end']//1000
                item=curve['models'][arm+str(i)]
                key,_,state=info(arm,i)
                assert item['key']==key and item['updates']==1000*i and item['steps']==1000*i*STEPS
                assert item['telemetry']==state
            assert r['model']==curve['models'][arm+str((offset+r['updates'])//1000)]['telemetry']
            parts=[]
            for rank in r['ranks']:
                path=directory/f"coverage-{arm}-{rank['seed']}.pt"
                assert digest(path)==rank['coverage']
                parts.append(load(path)['rows'].numpy())
            blocks.append(parts)
            runs.append(r)
        result[arm]=dict(segments=runs,**aggregate(runs,blocks))
    offset=0
    for a,b in zip(result['control']['segments'],result['tree']['segments'],strict=True):
        pair(a,b,offset)
        offset+=a['updates']
    assert offset==1000*n
    return dict(start=START,bank=curve['bank'],smoke=warm,training=result)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(combine(Path(sys.argv[1]),json.loads(Path(sys.argv[2]).read_text())),
                     indent=2,allow_nan=False))
