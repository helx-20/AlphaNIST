"""Anchor every capacity run to the completed independent scorer trial."""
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
from capacity_order import NAMES,LIMITS,PILOT,FORMAL,bind,parameters
from capacity_check import Replay
from capacity_stats import aggregate,inference

CODE='a119813d937039a4765e0d3ba59cd3e982e972f934d8a5366461374a94da3a6f'
MODEL='963cd61807e8b127db8cb97ae65e4ce056afeaadab942fdc6bb02a918a11b0fd'
CENTER='786c75554baa06d8b445405fcbdae2b38554f118d899959ffdccd5a407701f13'
HOLD='af1cb8d498a5b4f7562801c7bb58dab18729fc837115b9a8af36cae0996a7edc'
LOG='9852b2ecff90822a35be6d39a301ccb048e37428e737751d20db8915b348af5b'


def signed_record(g,rec):
    assert g['t'] in range(FIRST,END,32) and g['paths']>0 and g['full_gap']==0.
    r,e=g['reference_norm'],g['difference_norm']
    assert np.isfinite([r,e,g['full_relative']]).all() and r>=0. and e>=0.
    assert 0<=g['nonzero_mass']<=4096*32 and type(g['both_zero']) is bool
    if g['both_zero']:
        assert r==e==g['full_relative']==0.
    else:
        assert r>0. and 0.<=g['full_relative']<.001
        np.testing.assert_allclose(g['full_relative'],e/r,atol=1.e-15,rtol=1.e-12)
    return dict(index=rec['index'],rank=rec['rank'],gpu=rec['gpu'],**g)


def run(jobs,root,work,mode,decision,*,transport=None):
    version,code,parts0,pilot0,receipt0=('fz27',CODE,FORMAL,PILOT,'capacity76pilot.json') if transport is None else (
        transport.identifier,transport.code,transport.parts,transport.pilot,transport.label)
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
    if transport is not None:
        law=transport.prepare(root,work,seen,law,center,source,NAMES,material)
    parts=[('Pilot',pilot0)] if pilot else parts0
    n=4 if pilot else 96
    if not pilot:
        path=work/receipt0
        a=json.loads(path.read_bytes())
        assert (a['count'],a['mode'],a['version'],a['center'],a['decision'])==(4,'pilot',code,center,decision)
        assert a['source']==source and tuple(a['arms'])==NAMES and a['early']==early
        assert a['max_gap'] is not None and a['max_gap']<.001
        include(seen,a['records'],8)
        if transport is not None:
            transport.check_pilot(a)
        trial=sha(path)
    raw=[]
    blocks=[]
    proofs=[]
    records=[]
    for label,first in parts:
        folder,cards=locate(jobs,'Judge',label,n,version,code)
        for i in range(first,first+n):
            pair=[]
            for rank in (0,1):
                r,z,j,rec=unit(folder,i,rank,'judge',law,material,seen,cards)
                assert r['center']==center['sha'] and r['decision']==decision
                assert r['source']==source and r['refit']==MODEL
                q=inspect(r,z,j,early,(head,model),pilot,Replay(source,j.pool),limit=max(LIMITS))
                pair.append(vector(q))
                if transport is not None:
                    transport.add(r,z,j,pair[-1])
                raw.append(q)
                rec.update(counts=r['counts'],union=r['union'],reference=r['refs'],quota=q['quota'])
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
    detail=aggregate(raw,source)
    for field,name in [('reference','reference'),('openings','new'),('quota','quota'),('union','union')]:
        assert detail[field]==sum(i[name] for i in records)
    np.testing.assert_allclose(normalize(x.sum(0)),detail['mean'],rtol=1.e-9,atol=1.e-10)
    stats=None if pilot or transport is not None else inference(x.reshape(3,96,17))
    if stats and not stats['invalid']:
        np.testing.assert_allclose(detail['mean'],stats['mean'],rtol=1.e-9,atol=1.e-10)
    result=dict(mode=mode,version=code,policy=POLICY,head=FITTED,fit=FIT_LOG,prior=PRIOR,pin=PIN,risk=RISK,
                nets=NETS,table=LAW,material=material,decision=decision,source=source,early=early,arms=NAMES,refit=LOG,holdout=HOLD,
                center=center,trial=trial,window=[FIRST,STOP],horizon=END,times=list(CLOCK),checks=len(CHECK),
                count=len(x),proofs=proofs,max_gap=max((t['full_relative'] for t in proofs if not t['both_zero']),default=None),max_copy=max(q['err'] for q in raw),
                max_forecast=max(q['pred_err'] for q in raw),detail=detail,stats=stats,
                measure=x.tolist(),records=records)
    return result if transport is None else transport.finish(result)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(*map(Path,sys.argv[1:-2]),*sys.argv[-2:]),indent=1,allow_nan=False))
