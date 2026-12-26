"""Verify three coupled suffixes and the independent reference in each card-batch."""
from pathlib import Path
import json,sys
import torch
import numpy as np
from stream_read import FITTED,POLICY,PIN,LAW,RISK,NETS,FIT_LOG,PRIOR,inputs,locate,unit,sha
from stream_report import calibration,include
from stream_order import FIRST,STOP,END
from mirror_check import inspect
from mirror_stats import vector,aggregate,inference
from mirror_order import NAMES,PILOT,FORMAL
from stream_order import CHECK,CLOCK
from refit_head import load_refit,SOURCES
from capacity_order import bind,parameters
from capacity_report import CENTER,MODEL,HOLD,LOG,signed_record
CODE='c46d21d84dd305ae27c0bedf495211fb464e7c3aba0c8036d2a12646b9e62ee7'


def run(jobs,root,work,mode,decision,*,transport=None):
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
    identifier,version,label,probe,formal='fz33',CODE,'mirror76pilot.json',PILOT,FORMAL
    if transport is not None:
        law=transport.prepare(root,work,seen,law,center,source,material)
        identifier,version,label=transport.identifier,transport.code,transport.label
        probe,formal=transport.pilot,transport.parts
    reduced=transport is not None and identifier in ('fz41','fz42')
    if reduced:
        assert tuple(name for name,_ in formal)==('First','Second','Third')
        assert [i for name,i in formal]==[dict(fz41=27100,fz42=28100)[identifier]+96*k for k in range(3)]
        formal=formal[:1]
    parts=[('Pilot',probe)] if pilot else formal
    n=4 if pilot else 96
    if not pilot:
        path=work/label
        a=json.loads(path.read_bytes())
        assert (a['count'],a['mode'],a['version'],a['center'],a['decision'])==(4,'pilot',version,center,decision)
        assert a['source']==source and tuple(a['arms'])==NAMES and a['early']==early
        assert a['max_gap'] is not None and a['max_gap']<.001
        if transport is not None:
            transport.check_pilot(a,sha(path))
        include(seen,a['records'],8)
        trial=sha(path)
    raw=[]
    blocks=[]
    proofs=[]
    records=[]
    for label,first in parts:
        folder,cards=locate(jobs,'Judge',label,n,identifier,version)
        for i in range(first,first+n):
            pair=[]
            for rank in (0,1):
                r,z,j,rec=unit(folder,i,rank,'judge',law,material,seen,cards)
                assert r['center']==center['sha'] and r['decision']==decision
                assert r['source']==source and r['refit']==MODEL
                q=inspect(r,z,j,(head,model),pilot)
                if transport is not None:
                    transport.add(r,z,j,q)
                pair.append(vector(q))
                raw.append(q)
                rec.update(counts=r['counts'],union=r['union'],reference=r['refs'],quota=q['quota'],
                           lengths=q['steps'].sum(0).tolist(),common=int(q['steps'][:,:2].min(1).sum()))
                records.append(rec)
                assert len({g['t'] for g in r['proof']})==len(r['proof'])
                proofs.extend(signed_record(g,rec) for g in r['proof'])
            blocks.append(np.sum(pair,axis=0))
    x=np.stack(blocks)
    assert len(raw)==len(records)==2*len(x)==(8 if pilot else (192 if reduced else 576))
    assert len({r['initial'] for r in records})==len(records)
    assert bool(proofs)==pilot
    if pilot:
        assert {(g['index'],g['rank']) for g in proofs if not g['both_zero']}=={(r['index'],r['rank']) for r in records}
    detail=aggregate(raw)
    for field in ('reference','quota','union','common'):
        assert detail[field]==sum(i[field] for i in records)
    assert detail['openings']==sum(i['new'] for i in records)
    assert np.sum([v['lengths'] for v in records],0).tolist()==detail['duration']
    stats=None if pilot or transport is not None else inference(x.reshape(3,96,14))
    result=dict(mode=mode,version=version,policy=POLICY,head=FITTED,fit=FIT_LOG,prior=PRIOR,pin=PIN,risk=RISK,
                nets=NETS,table=LAW,material=material,decision=decision,source=source,early=early,arms=NAMES,refit=LOG,holdout=HOLD,
                center=center,trial=trial,window=[FIRST,STOP],reference_window=[FIRST,STOP],horizon=END,times=list(CLOCK),checks=len(CHECK),
                count=len(x),proofs=proofs,max_gap=max((t['full_relative'] for t in proofs if not t['both_zero']),default=None),max_copy=max(q['err'] for q in raw),
                max_rounding=max(q['rounding'] for q in raw),max_forecast=max(q['pred_err'] for q in raw),detail=detail,stats=stats,
                measure=x.tolist(),records=records)
    if transport is not None:
        transport.finish(result)
    return result


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(*map(Path,sys.argv[1:-2]),*sys.argv[-2:]),indent=1,allow_nan=False))
