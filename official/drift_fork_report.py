"""Bind the pilot, fixed pricing run and two disjoint samples before measuring transport."""
from pathlib import Path
import json,sys
import numpy as np
import torch
from drift_order import (ACTOR,RISK,NETS,LAW,TRAINING,NAMES,SAME,PRECISION,PARENT,
                         QUOTE,PILOT,FORMAL,prices,quote)
from drift_read import sources,calibration,Review,batch,read_unit,CODE,OLD_FORMAL
from drift_fork_stats import compare,identical
from stream_read import sha,FITTED,PIN,FIT_LOG,PRIOR
from stream_report import include
from stream_order import CHECK,CLOCK,FIRST,STOP,END
from stream_evidence import inspect,vector
from stream_stats import normalize
from refit_stats import aggregate
from refit_report import signed_record,MODEL,LOG,HOLD


def check_witness(root,mode,center,rates,proof,seen):
    path=root/f'drift76{mode}.json'
    r=json.loads(path.read_bytes())
    assert r['mode']==mode and r['version']==CODE and r['center']==center
    assert r['head']==FITTED and r['model']==MODEL and r['parent']==PARENT
    assert r['precision']==PRECISION and tuple(r['rates'])==rates and r['decision']==proof
    n,start=(4,PILOT) if mode=='pilot' else (32,QUOTE)
    assert r['count']==n and r['arms']==list(NAMES)
    rows=r['records']
    assert [(z['index'],z['rank']) for z in rows]==[(i,k) for i in range(start,start+n) for k in (0,1)]
    if mode=='pilot':
        assert 0.<=r['max_gap']<.001 and 0.<=r['max_forecast']<.1 and 0.<=r['max_copy']<1.e-5
        assert {(p['index'],p['rank']) for p in r['proofs'] if not p['both_zero']}=={(t['index'],t['rank']) for t in rows}
    include(seen,rows,2*n)
    return sha(path)


def run(jobs,root,work,mode):
    assert mode in ('price','pilot','formal')
    pilot=mode=='pilot'
    data=sources(root,work)
    material,seen,law,heads,prior=data
    check=calibration(jobs,work,'check',data)
    center=calibration(jobs,work,'run',data)
    include(seen,json.loads((work/'streamCenter76fz20-run.json').read_bytes())['records'],32)
    pilot_stamp=None
    proof='0'*64
    rates=SAME
    if mode!='price':
        proof=check_witness(work,'price',center,rates,proof,seen)
        rates=prices(work/'drift76price.json',proof,center['sha'],CODE)
        if not pilot:
            pilot_stamp=check_witness(work,'pilot',center,rates,proof,seen)
    parts,n={'pilot':([('Pilot',PILOT)],4),'price':([('Price',QUOTE)],32),'formal':(FORMAL,96)}[mode]
    raw=[]
    blocks=[]
    proofs=[]
    records=[]
    for label,first in parts:
        folder,cards=batch(jobs,'Judge',label,n)
        for i in range(first,first+n):
            pair=[]
            for rank in (0,1):
                r,z,j,rec=read_unit(folder,i,rank,'judge',law,material,seen,cards)
                assert r['center']==center['sha'] and r['decision']==proof and tuple(r['rates'])==rates
                q=inspect(r,z,j,8,heads,pilot,Review(rates),policy_digest=ACTOR)
                if mode=='price':
                    assert all(torch.equal(p['use'][:,1:],p['use'][:,1:2].expand(-1,3)) for p in z['panels'])
                pair.append(vector(q))
                raw.append(q)
                rec.update(counts=r['counts'],union=r['union'],reference=r['refs'],quota=q['quota'])
                records.append(rec)
                assert len({g['t'] for g in r['proof']})==len(r['proof'])
                proofs.extend(signed_record(g,rec) for g in r['proof'])
            blocks.append(np.sum(pair,axis=0))
    x=np.stack(blocks)
    assert len(raw)==len(records)==2*len(x)==2*len(parts)*n
    assert len({r['initial'] for r in records})==len(records)
    assert bool(proofs)==pilot
    if pilot:
        assert {(g['index'],g['rank']) for g in proofs if not g['both_zero']}=={(r['index'],r['rank']) for r in records}
    detail=aggregate(raw,names=NAMES,min_age=(32,8,8,8),head=(0,1,1,1))
    for field,name in [('reference','reference'),('openings','new'),('quota','quota'),('union','union')]:
        assert detail[field]==sum(i[name] for i in records)
    np.testing.assert_allclose(normalize(x.sum(0)),detail['mean'],rtol=1.e-9,atol=1.e-10)
    detail['space_shortfall']=16*len(CLOCK)*len(records)-detail['quota']
    assert detail['space_shortfall']>=0
    detail['offered']=16*len(CLOCK)*len(records)
    stats=config=None
    ties=identical(detail)
    if mode=='price':
        assert set(ties)>={'price8_minus_new8','scale8_minus_price8','scale8_minus_new8'}
        by=detail['schedules']['new8']
        config=quote(detail['mean'],by['real'],by['pred'])
    if mode=='formal':
        old=np.asarray(prior['measure']).reshape(3,96,17)
        stats=compare(old,x.reshape(3,96,17),ties)
        np.testing.assert_allclose(stats['mean72'],prior['detail']['mean'],rtol=1.e-9,atol=1.e-10)
        np.testing.assert_allclose(stats['mean80'],detail['mean'],rtol=1.e-9,atol=1.e-10)
    return dict(mode=mode,version=CODE,policy=ACTOR,head=FITTED,fit=FIT_LOG,pin=PIN,risk=RISK,prior=PRIOR,
                precision=PRECISION,old=OLD_FORMAL,training=TRAINING,parent=PARENT,nets=NETS,table=LAW,
                material=material,decision=proof,early=8,arms=NAMES,model=MODEL,refit=LOG,holdout=HOLD,
                rates=rates,quote=config,check=check,center=center,trial=pilot_stamp,window=[FIRST,STOP],horizon=END,
                times=list(CLOCK),checks=len(CHECK),count=len(x),proofs=proofs,
                max_gap=max((t['full_relative'] for t in proofs if not t['both_zero']),default=None),
                max_copy=max(q['err'] for q in raw),max_forecast=max(q['pred_err'] for q in raw),
                detail=detail,stats=stats,measure=x.tolist(),records=records)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(*map(Path,sys.argv[1:-1]),sys.argv[-1]),indent=1,allow_nan=False))
