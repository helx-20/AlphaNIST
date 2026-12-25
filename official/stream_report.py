"""Audit calibration, bind frozen receipts and aggregate independent dual-card records."""
from pathlib import Path
import json,sys
import numpy as np
import torch
from sequence_report import gate
from stream_read import CODE,FITTED,POLICY,PIN,LAW,RISK,NETS,FIT_LOG,PRIOR,inputs,locate,unit,sha
from stream_calibration import compute
from stream_order import arms,CHECK,CLOCK,FIRST,STOP,END
from stream_evidence import inspect,vector
from stream_stats import aggregate,summarize,normalize

FORMAL=(('First',12100),('Second',12196),('Third',12292))


def include(seen,rec,num):
    before=len(seen)
    assert len(rec)==num
    for r in rec:
        assert len(r['rng'])==64 and r['rng'] not in seen
        seen.add(r['rng'])
    assert len(seen)==before+num


def calibration(jobs,root,work,stage,seen):
    stem=work/f'streamCenter76fz20-{stage}'
    model=stem.with_suffix('.pt')
    record=stem.with_suffix('.json')
    fingerprint=sha(model)
    z=torch.load(model,map_location='cpu',weights_only=True)
    result,spec=compute(jobs,root,work,stage)
    assert all(torch.equal(a,b) for a,b in zip(z.pop('centers'),result['centers'],strict=True))
    assert z==spec and sha(model)==fingerprint
    raw=json.loads(record.read_bytes())
    assert json.loads(json.dumps(dict(**spec,sha=fingerprint),allow_nan=False))==raw
    include(seen,spec['records'],2 if stage=='check' else 32)
    return dict(sha=fingerprint,receipt=sha(record),indices=spec['indices'],mass=spec['mass'],inner=spec['inner'])


def run(jobs,root,work,mode):
    assert mode in ('pilot','formal')
    pilot=mode=='pilot'
    material,seen,law,head=inputs(root,work)
    center=check=calibration(jobs,root,work,'check',seen)
    decision='0'*64
    early=8
    trial=None
    parts=[('Pilot',12910)] if pilot else FORMAL
    n=4 if pilot else 96
    if not pilot:
        src=work/'early76formal.json'
        prev=json.loads(src.read_bytes())
        decision=sha(src)
        early=gate(prev)
        include(seen,prev['records'],1024)
        path=work/'stream76pilot.json'
        a=json.loads(path.read_bytes())
        assert (a['count'],a['mode'],a['version'],a['center'],a['early'])==(4,'pilot',CODE,check,8)
        assert a['max_gap'] is not None and a['max_gap']<.001
        include(seen,a['records'],8)
        trial=sha(path)
        center=calibration(jobs,root,work,'run',seen)
    raw=[]
    blocks=[]
    proofs=[]
    records=[]
    for label,first in parts:
        folder,cards=locate(jobs,'Judge',label,n)
        for i in range(first,first+n):
            pair=[]
            for rank in (0,1):
                r,z,j,rec=unit(folder,i,rank,'judge',law,material,seen,cards)
                assert r['center']==center['sha'] and r['decision']==decision
                q=inspect(r,z,j,early,head,pilot)
                pair.append(vector(q))
                raw.append(q)
                rec.update(counts=r['counts'],union=r['union'],reference=r['refs'],quota=q['quota'])
                records.append(rec)
                proofs.extend(g['full_relative'] for g in r['proof'])
            blocks.append(np.sum(pair,axis=0))
    x=np.stack(blocks)
    assert len(raw)==len(records)==2*len(x)==(8 if pilot else 576)
    assert len({r['initial'] for r in records})==len(records)
    assert bool(proofs)==pilot
    detail=aggregate(raw,early)
    for field,name in [('reference','reference'),('openings','new'),('quota','quota'),('union','union')]:
        assert detail[field]==sum(i[name] for i in records)
    np.testing.assert_allclose(normalize(x.sum(0)),detail['mean'],rtol=1.e-9,atol=1.e-10)
    stats=None if pilot else summarize(x.reshape(3,96,17),early)
    if stats and not stats['invalid']:
        np.testing.assert_allclose(detail['mean'],stats['mean'],rtol=1.e-9,atol=1.e-10)
    return dict(mode=mode,version=CODE,policy=POLICY,head=FITTED,fit=FIT_LOG,prior=PRIOR,pin=PIN,risk=RISK,
                nets=NETS,table=LAW,material=material,decision=decision,early=early,arms=arms(early),
                center=center,trial=trial,window=[FIRST,STOP],horizon=END,times=list(CLOCK),checks=len(CHECK),
                count=len(x),max_gap=max(proofs,default=None),max_copy=max(q['err'] for q in raw),
                max_forecast=max(q['pred_err'] for q in raw),detail=detail,stats=stats,
                measure=x.tolist(),records=records)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(*map(Path,sys.argv[1:-1]),sys.argv[-1]),indent=1,allow_nan=False))
