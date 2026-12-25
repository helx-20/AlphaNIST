"""Bind proposal, fork head, centers, rank receipts and the pre-evaluation fit."""
from pathlib import Path
import sys,json
import numpy as np
import torch
from capacity_order import NAMES as HISTORIC,bind
from capacity_report import CENTER,MODEL,LOG,HOLD,signed_record
from stream_read import inputs,sha,locate,unit,LAW,POLICY,NETS,RISK,FITTED,PIN
from stream_report import calibration,include
from stream_order import FIRST,END
from refit_head import load_refit,SOURCES
from proposal_report import Transport,independently_flatten
from proposal_draw import FIRST as PRIOR,OLD,NEW,stamp,evidence
from boundary_order import EDGE,FORMAL,PILOT,CAP,REFERENCE
from boundary_check import read
from boundary_rule import train
from boundary_stats import summary

CODE='daf748669f0583ead836eb86e04e9c2cb0dffcc10ee0426d2d4924ecb797ae49'
NAME='fz38'


def run(jobs,root,work,mode,decision,gate,expected):
    assert mode in ('pilot','fit','formal')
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
    assert source=='new8'
    transport=Transport(work,gate,decision)
    law=transport.prepare(root,work,seen,law,center,source,HISTORIC,material)
    # The flat table is reconstructed from the certified bin endpoints, not a
    # subtraction of adjacent CDF entries. Obtain the original from the same catalog.
    from stream_read import check,BANK,score_table,parent_risk,REFERENCE as PARENT
    cells=check(root,BANK)['cells']
    _,q0=score_table(cells,parent_risk(root,'growplain',PARENT)['scores'])
    q=independently_flatten(q0.numpy(),transport.bins)
    assert stamp(q)==NEW
    cdf=q.cumsum()
    cdf[-1]=1.
    np.testing.assert_array_equal(law[0],cdf)
    u=1./(len(q)*q)
    common=dict(policy=POLICY,head=FITTED,refit=MODEL,log=LOG,pin=PIN,table=LAW,original=OLD,actual=NEW,
                nets=NETS,risk=RISK,center=center,material=material,decision=decision,gate=gate,
                version=CODE,source=source,window=[FIRST,EDGE],end=END,ref=REFERENCE,cap=CAP)
    assert list(expected) and len(expected)==dict(pilot=1,fit=2,formal=3)[mode] and expected[0]==CODE
    priors={}
    if not pilot:
        a=evidence(work/'boundary76pilot.json',expected[1])
        assert a['mode']=='pilot' and a['count']==4 and a['max_gap']<.001
        assert all(a[k]==json.loads(json.dumps(v)) for k,v in common.items())
        include(seen,a['records'],8)
        transport.initial.update(g['initial'] for g in a['records'])
        assert len(transport.initial)==1160
        priors['pilot']=expected[1]
    if mode=='formal':
        h=evidence(work/'boundary76fit.json',expected[2])
        assert all(h[k]==json.loads(json.dumps(v)) for k,v in common.items())
        assert h['mode']=='fit' and h['count']==96 and h['prior']==priors
        priors['fit']=expected[2]
    parts={'pilot':(('Pilot',PILOT),),'fit':FORMAL[:1],'formal':FORMAL}[mode]
    n=4 if pilot else 96
    records=[]
    proofs=[]
    data=[]
    fit=None
    for label,first in parts:
        folder,cards=locate(jobs,'Judge',label,n,NAME,CODE)
        for i in range(first,first+n):
            for rank in (0,1):
                r,z,j,rec=unit(folder,i,rank,'judge',law,material,seen,cards)
                assert (r['center'],r['decision'],r['source'],r['refit'])==(center['sha'],decision,source,MODEL)
                assert r['initial'] not in transport.initial
                transport.initial.add(r['initial'])
                due=dict(old=OLD,new=NEW,baseline=PRIOR,gate=gate)
                a=r['proposal']
                assert 0<=a['discarded']<65536 and a==dict(due,discarded=a['discarded'])
                row=read(r,z,j,(head,model),pilot,u)
                rec.update(total=r['refs'],reference=int(row['base'][0]),starts=int(row['base'][7]),
                           fresh=row['fresh'],positive=row['high'],low=len(row['low']),kept=len(row['pair']))
                data.append(row)
                records.append(rec)
                assert len({g['t'] for g in r['proof']})==len(r['proof'])
                proofs.extend(signed_record(g,rec) for g in r['proof'])
        if pilot or label=='First':
            assert len(data)==2*n
            params,fit=train(data)
            if mode=='formal':
                # Verify before opening a single held-out block.
                assert records==h['records'] and fit==h['fit']
    assert len(data)==len(records)==2*n*len(parts) and fit is not None
    if pilot:
        assert {(g['index'],g['rank']) for g in proofs if not g['both_zero']}=={(r['index'],r['rank']) for r in records}
    else:
        assert not proofs
    result=dict(**common,mode=mode,prior=priors,count=len(data)//2,fit=fit,
                max_gap=max((g['full_relative'] for g in proofs if not g['both_zero']),default=None),
                max_predict=max(q['gap'] for q in data),max_copy=max(q['error'] for q in data),
                proofs=proofs,records=records)
    if mode!='fit':
        rows=data if pilot else data[192:]
        result['held']=summary(params,rows,fit,not pilot)
    return result


if __name__=='__main__':
    torch.set_num_threads(2)
    jobs,root,work=map(Path,sys.argv[1:4])
    print(json.dumps(run(jobs,root,work,*sys.argv[4:7],sys.argv[7:]),indent=1,allow_nan=False))
