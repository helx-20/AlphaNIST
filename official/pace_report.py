"""Anchor every capacity run to the completed independent scorer trial."""
from pathlib import Path
import json,sys
import torch
import numpy as np
from stream_read import FITTED,POLICY,PIN,LAW,RISK,NETS,FIT_LOG,PRIOR,inputs,locate,unit,sha
from stream_report import calibration,include
from stream_order import FIRST,STOP,END
from stream_evidence import inspect,vector
from stream_stats import normalize
from refit_head import load_refit,SOURCES
from capacity_order import bind,parameters
from capacity_report import CENTER,MODEL,HOLD,LOG,signed_record
from pace_order import NAMES,CHECK,CLOCK,LAST,PILOT,FORMAL
from pace_check import VerifyPace,focus
from pace_stats import aggregate,inference

CODE='0136953fa2565c3dcae81dc28d42401eedd2f0e3e81f93d301204d76bbbe481e'


def run(jobs,root,work,mode,decision):
    assert mode in ('pilot','formal')
    pilot=mode=='pilot'
    material,seen,law,head=inputs(root,work)
    center=calibration(jobs,root,work,'run',seen)
    assert center['sha']==CENTER and center['indices']==list(range(12000,12016))
    model=load_refit(work/'refitHead76.pt',MODEL,head,'cpu')
    for name,sig,key,n in [('expand',SOURCES[0],'source',512),('early',SOURCES[1],'records',1024)]:
        path=work/(name+'76formal.json')
        assert sha(path)==sig
        include(seen,json.loads(path.read_bytes())[key],n)
    receipt=work/'refitLog76.json'
    assert sha(receipt)==LOG and sha(work/'refitHold76.json')==HOLD
    meta=json.loads(receipt.read_bytes())
    assert meta['holdout']==model['holdout']==HOLD and meta['head']==MODEL
    assert model['data']==meta['data']['input']
    source=bind(work/'trial76formal.json',decision)
    parent=json.loads((work/'trial76formal.json').read_bytes())
    assert parent['center']==center and parent['trial']==sha(work/'trial76pilot.json')
    include(seen,json.loads((work/'trial76pilot.json').read_bytes())['records'],8)
    include(seen,parent['records'],576)
    _,early=parameters(source)
    trial=None
    assert source=='new8' and early==8
    parts=[('Pilot',PILOT)] if pilot else FORMAL
    n=4 if pilot else 96
    if not pilot:
        path=work/'pace76pilot.json'
        a=json.loads(path.read_bytes())
        assert (a['count'],a['mode'],a['version'],a['center'],a['decision'])==(4,'pilot',CODE,center,decision)
        assert a['source']==source and tuple(a['arms'])==NAMES and a['early']==early
        assert a['max_gap'] is not None and a['max_gap']<.001
        include(seen,a['records'],8)
        trial=sha(path)
    raw=[]
    blocks=[]
    proofs=[]
    records=[]
    for label,first in parts:
        folder,cards=locate(jobs,'Judge',label,n,'fz30',CODE)
        for i in range(first,first+n):
            pair=[]
            for rank in (0,1):
                r,z,j,rec=unit(folder,i,rank,'judge',law,material,seen,cards)
                assert r['center']==center['sha'] and r['decision']==decision
                assert r['source']==source and r['refit']==MODEL
                q=inspect(r,z,j,early,(head,model),pilot,VerifyPace(i,rank),limit=32,checks=CHECK,clock=CLOCK)
                focus(r,q,j,rec)
                pair.append(vector(q))
                raw.append(q)
                windows=q['usage'].reshape(4,4,4,6)
                # A spent, the two B budgets and their unused amounts, plus actual copy steps.
                allocation=[]
                for t in windows:
                    w=t.sum(0)
                    allocation.append([int(w[0,4]),*t[0,1].tolist(),*t[2,1].tolist(),*w[[0,2,3],5].tolist()])
                rec.update(counts=r['counts'],union=r['union'],reference=r['refs'],quota=q['quota'],allocation=allocation)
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
    result=dict(mode=mode,version=CODE,policy=POLICY,head=FITTED,fit=FIT_LOG,prior=PRIOR,pin=PIN,risk=RISK,
                nets=NETS,table=LAW,material=material,decision=decision,source=source,early=early,arms=NAMES,refit=LOG,holdout=HOLD,
                center=center,trial=trial,window=[FIRST,LAST],reference_window=[FIRST,STOP],horizon=END,times=list(CLOCK),checks=len(CHECK),
                count=len(x),proofs=proofs,max_gap=max((t['full_relative'] for t in proofs if not t['both_zero']),default=None),max_copy=max(q['err'] for q in raw),
                max_forecast=max(q['pred_err'] for q in raw),detail=detail,stats=stats,
                measure=x.tolist(),records=records)
    return result


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(*map(Path,sys.argv[1:-2]),*sys.argv[-2:]),indent=1,allow_nan=False))
