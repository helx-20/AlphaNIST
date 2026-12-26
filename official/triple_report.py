"""Rebuild the pre-action score ranking from each original antithetic pair and independent third path."""
from pathlib import Path
import json
import sys
import torch
import numpy as np
from mirror_check import inspect
from mirror_order import PILOT,FORMAL
from mirror_report import CODE,MODEL
from mirror_stats import vector
from refit_head import PRICE,load_refit
from stream_order import CLOCK,FIRST
from stream_read import inputs,locate,unit,sha
from triple_stats import totals,verify,fit,audit,CAP,FIELDS,WIDTH

SOURCES={'pilot':'cff3cab0294c722487b0196a029b7fd780909f1928622183fd716809f734531d','formal':'c1c48da50134ece77e93f111ce6a5ef83800ea90eacf7531dce528b6f4dae472'}


def rows(z,j,q):
    table=np.zeros((len(CAP),FIELDS))
    p=0
    assert tuple(v['t'] for v in z['panels'] if v['t']>=FIRST)==tuple(CLOCK)
    for v in z['panels']:
        if v['t']<FIRST:
            continue
        lane=v['src'][::2].numpy()
        np.testing.assert_array_equal(np.repeat(lane,2),v['src'])
        idx=j.at(v['t'],lane)
        w=j.weight[j.slot[idx]].astype(np.float64)
        h,d=v['pred'].numpy()[lane,1,:].T
        assert (h>0.).all() and (d>=1.).all() and (d<=350.).all()
        rate=(w*w)*h/d
        score=v['scores'].numpy()[lane,1]
        np.testing.assert_allclose(rate,PRICE+score/d,rtol=1.e-11,atol=1.e-8)
        assert (score>0.).all()
        assert p==v['offset']
        end=p+len(lane)
        part=totals(lane,rate,v['fresh'],q['steps'][p:end],q['gain'][p:end])
        table+=part
        p=end
    assert p==len(q['steps'])==table[-1,0]
    a=np.r_[vector(q),table.ravel()]
    assert a.shape==(WIDTH,)
    verify(a[None,:])
    return a


def run(jobs,root,work,mode,lock=None):
    assert mode in ('pilot','fit','formal') and (lock is not None)==(mode=='formal')
    pilot=mode=='pilot'
    parent='pilot' if pilot else 'formal'
    path=work/f'mirror76{parent}.json'
    assert sha(path)==SOURCES[parent]
    data=json.loads(path.read_bytes())
    assert data['mode']==parent and data['version']==CODE and data['source']=='new8'
    assert pilot or data['trial']==SOURCES['pilot']
    old=np.asarray(data['measure'])
    assert old.shape==(4 if pilot else 288,14)
    material,seen,law,head=inputs(root,work)
    model=load_refit(work/'refitHead76.pt',MODEL,head,'cpu')
    assert data['material']==json.loads(json.dumps(material))
    n=4 if pilot else 96
    parts={'pilot':(('Pilot',PILOT),),'fit':FORMAL[:1],'formal':FORMAL[1:]}[mode]
    start=0 if mode!='formal' else 96
    if mode=='formal':
        p=work/'triple76fit.json'
        assert sha(p)==lock
        train=json.loads(p.read_bytes())
        assert train['source']==SOURCES['formal'] and train['mode']=='fit'
        x=np.asarray(train['measure'])
        np.testing.assert_allclose(x[:,:14],old[:96],rtol=2.e-14,atol=1.e-11)
        policy=fit(x)
        assert policy==train['policy']
        seen.update(r['rng'] for r in data['records'][:192])
    out=[]
    for label,first in parts:
        folder,cards=locate(jobs,'Judge',label,n,'fz33',CODE)
        for i in range(first,first+n):
            both=[]
            k=start+len(out)
            for rank in (0,1):
                r,z,j,rec=unit(folder,i,rank,'judge',law,material,seen,cards)
                saved=data['records'][2*k+rank]
                assert all(saved[name]==item for name,item in rec.items())
                assert r['source']==data['source'] and r['refit']==MODEL and r['center']==data['center']['sha']
                assert r['decision']==data['decision']
                q=inspect(r,z,j,(head,model),pilot)
                assert saved['union']==len(q['steps']) and saved['quota']==q['quota']
                assert saved['lengths']==q['steps'].sum(0).tolist()
                both.append(rows(z,j,q))
            out.append(both[0]+both[1])
            np.testing.assert_allclose(out[-1][:14],old[k],rtol=2.e-14,atol=1.e-11)
    x=np.stack(out)
    assert x.shape==(len(parts)*n,WIDTH)
    verify(x)
    if mode=='fit':
        policy=fit(x)
    elif pilot:
        policy=None
    stats=audit(x,policy) if mode=='formal' else None
    return dict(mode=mode,source=SOURCES[parent],lock=lock,first=parts[0][1],last=parts[-1][1]+n-1,
                count=len(x),measure=x.tolist(),policy=policy,stats=stats)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(*map(Path,sys.argv[1:4]),*sys.argv[4:]),indent=1,allow_nan=False))
