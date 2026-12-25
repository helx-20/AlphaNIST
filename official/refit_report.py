"""Bind full training/validation manifests before computing the four price rules."""
from pathlib import Path
import json,sys
import torch
import numpy as np
from stream_read import FITTED,POLICY,PIN,LAW,RISK,NETS,FIT_LOG,PRIOR,inputs,locate,unit,sha
from stream_report import calibration,include
from stream_order import CHECK,CLOCK,FIRST,STOP,END
from stream_evidence import inspect,vector
from stream_stats import normalize
from refit_head import load_refit,SOURCES
from refit_order import NAMES
from refit_check import Replay
from refit_stats import aggregate,inference

CODE='745cbf9cfa6ac9ffcd54c66bdc6e1dc6e2c0534deb9d1851d07010417989a276'
MODEL='963cd61807e8b127db8cb97ae65e4ce056afeaadab942fdc6bb02a918a11b0fd'
CENTER='786c75554baa06d8b445405fcbdae2b38554f118d899959ffdccd5a407701f13'
HOLD='af1cb8d498a5b4f7562801c7bb58dab18729fc837115b9a8af36cae0996a7edc'
LOG='9852b2ecff90822a35be6d39a301ccb048e37428e737751d20db8915b348af5b'
FORMAL=(('First',13100),('Second',13196),('Third',13292))


def run(jobs,root,work,mode):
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
    decision=MODEL
    early=8
    trial=None
    parts=[('Pilot',13910)] if pilot else FORMAL
    n=4 if pilot else 96
    if not pilot:
        path=work/'trial76pilot.json'
        a=json.loads(path.read_bytes())
        assert (a['count'],a['mode'],a['version'],a['center'],a['decision'])==(4,'pilot',CODE,center,MODEL)
        assert a['max_gap'] is not None and a['max_gap']<.001
        include(seen,a['records'],8)
        trial=sha(path)
    raw=[]
    blocks=[]
    proofs=[]
    records=[]
    for label,first in parts:
        folder,cards=locate(jobs,'Judge',label,n,'fz21',CODE)
        for i in range(first,first+n):
            pair=[]
            for rank in (0,1):
                r,z,j,rec=unit(folder,i,rank,'judge',law,material,seen,cards)
                assert r['center']==center['sha'] and r['decision']==decision
                q=inspect(r,z,j,early,(head,model),pilot,Replay())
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
    detail=aggregate(raw)
    for field,name in [('reference','reference'),('openings','new'),('quota','quota'),('union','union')]:
        assert detail[field]==sum(i[name] for i in records)
    np.testing.assert_allclose(normalize(x.sum(0)),detail['mean'],rtol=1.e-9,atol=1.e-10)
    stats=None if pilot else inference(x.reshape(3,96,17))
    if stats and not stats['invalid']:
        np.testing.assert_allclose(detail['mean'],stats['mean'],rtol=1.e-9,atol=1.e-10)
    return dict(mode=mode,version=CODE,policy=POLICY,head=FITTED,fit=FIT_LOG,prior=PRIOR,pin=PIN,risk=RISK,
                nets=NETS,table=LAW,material=material,decision=decision,early=early,arms=NAMES,refit=LOG,holdout=HOLD,
                center=center,trial=trial,window=[FIRST,STOP],horizon=END,times=list(CLOCK),checks=len(CHECK),
                count=len(x),max_gap=max(proofs,default=None),max_copy=max(q['err'] for q in raw),
                max_forecast=max(q['pred_err'] for q in raw),detail=detail,stats=stats,
                measure=x.tolist(),records=records)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(*map(Path,sys.argv[1:-1]),sys.argv[-1]),indent=1,allow_nan=False))
