"""Audit clock choices and durations before reporting net estimates and paired intervals."""
from pathlib import Path
import json,sys
import torch
import numpy as np
from stream_read import FITTED,POLICY,PIN,LAW,RISK,NETS,FIT_LOG,PRIOR,inputs,locate,unit,sha
from stream_report import calibration,include
from stream_order import FIRST,STOP,END
from stream_evidence import inspect,vector
from stream_stats import normalize
from refit_report import signed_record
from cadence_order import NAMES,CLOCK,CHECK
from cadence_check import VerifyCadence
from cadence_stats import aggregate,inference

CODE='1c82667da64127f6ddc7d09a13c5fb2030a398471c85901a523549e2c2d9ae96'
CENTER='786c75554baa06d8b445405fcbdae2b38554f118d899959ffdccd5a407701f13'
FORMAL=(('First',16100),('Second',16196),('Third',16292))


def run(jobs,root,work,mode):
    assert mode in ('pilot','formal')
    pilot=mode=='pilot'
    material,seen,law,head=inputs(root,work)
    center=calibration(jobs,root,work,'run',seen)
    assert center['sha']==CENTER and center['indices']==list(range(12000,12016))
    decision=FITTED
    early=32
    trial=None
    parts=[('Pilot',16910)] if pilot else FORMAL
    n=4 if pilot else 96
    if not pilot:
        path=work/'cadence79pilot.json'
        a=json.loads(path.read_bytes())
        assert (a['count'],a['mode'],a['version'],a['center'],a['decision'])==(4,'pilot',CODE,center,FITTED)
        assert a['max_gap'] is not None and a['max_gap']<.001
        include(seen,a['records'],8)
        trial=sha(path)
    raw=[]
    blocks=[]
    proofs=[]
    records=[]
    for label,first in parts:
        folder,cards=locate(jobs,'Judge',label,n,'fz28',CODE)
        for i in range(first,first+n):
            pair=[]
            for rank in (0,1):
                r,z,j,rec=unit(folder,i,rank,'judge',law,material,seen,cards)
                assert r['center']==center['sha'] and r['decision']==decision
                q=inspect(r,z,j,early,head,pilot,VerifyCadence(),checks=CHECK,clock=CLOCK)
                pair.append(vector(q))
                raw.append(q)
                rec.update(counts=r['counts'],union=r['union'],reference=r['refs'],quota=q['quota'],
                           ms=q['ms'].tolist(),capacity=q['capacity'].tolist())
                records.append(rec)
                assert len({g['t'] for g in r['proof']})==len(r['proof'])
                proofs.extend(signed_record(g,rec) for g in r['proof'])
            blocks.append(np.sum(pair,axis=0))
    x=np.stack(blocks)
    assert len(raw)==len(records)==2*len(x)==(8 if pilot else 576)
    assert len({r['initial'] for r in records})==len(records)
    assert bool(proofs)==pilot
    if pilot:
        assert {(g['index'],g['rank']) for g in proofs if not g['both_zero']}=={(r['index'],r['rank']) for r in records}
    detail=aggregate(raw)
    for field,name in [('reference','reference'),('openings','new'),('quota_bound','quota'),('union','union')]:
        assert detail[field]==sum(i[name] for i in records)
    np.testing.assert_allclose(normalize(x.sum(0)),detail['mean'],rtol=1.e-9,atol=1.e-10)
    stats=None if pilot else inference(x.reshape(3,96,17))
    if stats and not stats['invalid']:
        np.testing.assert_allclose(detail['mean'],stats['mean'],rtol=1.e-9,atol=1.e-10)
    return dict(mode=mode,version=CODE,policy=POLICY,head=FITTED,fit=FIT_LOG,prior=PRIOR,pin=PIN,risk=RISK,
                nets=NETS,table=LAW,material=material,decision=decision,early=early,arms=NAMES,
                center=center,trial=trial,window=[FIRST,STOP],horizon=END,times=list(CLOCK),checks=len(CHECK),
                count=len(x),proofs=proofs,max_gap=max((t['full_relative'] for t in proofs if not t['both_zero']),default=None),max_copy=max(q['err'] for q in raw),
                max_forecast=max(q['pred_err'] for q in raw),detail=detail,stats=stats,
                measure=x.tolist(),records=records)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(*map(Path,sys.argv[1:-1]),sys.argv[-1]),indent=1,allow_nan=False))
