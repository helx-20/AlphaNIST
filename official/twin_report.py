"""Recompute common clocks, assignment, proof coverage and aggregate Gram matrices."""
import io,json,sys
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from stream_read import locate
from loan_order import CLOCK,FORMAL,PILOT
from loan_report import CODE,LOG,MODEL,POLICY,CENTER,HOLD
from capacity_report import signed_record
from twin_stats import infer
from twin_span import BANDS

PIN='8fc39ccbd098bc354e31af653f437e89cdedb2fe27ace21436072d48aec8fff8'
VERSION='fz36'


def load(path,key):
    b=path.read_bytes()
    assert sha256(b).hexdigest()==key,path
    return b


def moments(a):
    assert a.ndim==2 and a.shape[1]==2 and np.isfinite(a).all()
    x,y=a.astype(float).T
    return np.array([len(a),x.sum(),y.sum(),x@x,y@y,x@y])


def bands(m):
    assert m.shape==(5,6) and np.isfinite(m).all()
    output=[]
    for interval,(n,x,y,xx,yy,xy) in zip(BANDS,m,strict=True):
        assert n==int(n) and n>=0
        r=dict(band=interval,n=int(n),product=None,correlation=None)
        if n:
            r['product']=float(xy/n)
            vx,vy=xx-x*x/n,yy-y*y/n
            if vx>0 and vy>0:
                rho=float((xy-x*y/n)/np.sqrt(vx*vy))
                assert abs(rho)<=1.+1.e-10
                r['correlation']=rho
        output.append(r)
    return output


def partition(z):
    # Independent of event indices used by the recorder.
    t=[]; mask=[]
    for panel in z['panels']:
        if panel['t'] not in CLOCK:
            continue
        take=panel['use'][:,0]
        assert take.dtype==torch.bool and panel['offset']==len(t)
        mask.extend(take.tolist())
        t.extend([panel['t']]*len(take))
    m=np.asarray(mask,dtype=bool)
    return np.flatnonzero(m),np.array(t,dtype=np.int64)


def validate(z,rec,pilot):
    ids,t=partition(z)
    steps=z['steps'].numpy()
    assert len(t)==rec['union'] and len(ids)==rec['counts'][0] and steps.shape==(len(t),2)
    assert np.issubdtype(steps.dtype,np.integer) and (steps>0).all() and (steps<=342).all()
    s=z['twin']
    assert s['ids'].dtype==torch.long and np.array_equal(ids,s['ids'].numpy())
    g=s['gram'].numpy()
    assert g.shape==(len(ids),2,4,4) and g.dtype==np.float64
    assert np.isfinite(g).all() and np.array_equal(g,g.swapaxes(2,3))
    if len(ids):
        eig=np.linalg.eigvalsh(g[:,:,1:,1:])
        assert (eig[:,:,0]>=-1.e-12*np.maximum(1.,eig[:,:,-1])).all()
    expected=steps[ids].min(1)
    actual=np.zeros((len(t),3),dtype=np.int64)
    seen=[]
    required={}
    sigma=None
    byband=np.zeros((5,6))
    for w in s['witness']:
        i,tick,group=(w[key].numpy() for key in ('index','tick','group'))
        assert i.ndim==1 and len(i) and i.shape==tick.shape==group.shape
        assert i.dtype==tick.dtype==group.dtype==np.int64 and np.isin(i,ids).all()
        off=tick-t[i]
        assert (off>=0).all() and (off<steps[i].min(1)).all()
        seg=int(tick.min()//32*32)
        assert (tick<seg+32).all()
        seen.append(i*1024+tick)
        a,mu,sd=(w[key].numpy() for key in ('raw','mean','sd'))
        assert mu.dtype==sd.dtype==a.dtype==np.float32 and (sd>0).all()
        assert np.isfinite(mu).all() and np.isfinite(sd).all() and np.isfinite(a).all()
        assert a.shape==(len(i),2) and mu.shape==(len(i),2,8) and sd.shape==(8,)
        if sigma is None:
            sigma=sd
        np.testing.assert_array_equal(sd,sigma)
        distance=(((mu[:,0].astype(float)-mu[:,1].astype(float))/sd)**2).sum(1)
        key=np.where(off==0,0,np.where(distance<=1.,1,2))
        np.testing.assert_array_equal(key,group)
        np.add.at(actual,(i,group),1)
        for j in np.unique(key):
            k=(seg,int(j))
            assert k not in required
            required[k]=int(2*len(np.unique(i[key==j])))
        for b,(lo,hi) in enumerate(BANDS):
            byband[b]+=moments(a[(off+1>=lo)&(off+1<=hi)])
    assert sum(map(len,seen))==expected.sum()==byband[:,0].sum()
    assert not seen or len(np.unique(np.concatenate(seen)))==expected.sum()
    np.testing.assert_array_equal(actual[ids].sum(1),expected)
    assert (actual[ids,0]==1).all()
    for j in range(3):
        assert not g[actual[ids,j]==0,:,j+1,:].any()
    checks=[]
    for proof in s['proof']:
        assert pilot and proof['paths']==required.pop((proof['t'],proof['group']))
        checks.append(signed_record(proof,rec))
    assert not pilot or not required
    assert not len(ids) or sigma is not None
    ref=z['reference']
    totals=np.r_[len(ref['steps']),ref['steps'].sum().item(),ref['values'].numpy().sum(0),rec['new'],
                 steps[ids].mean(1).sum(),z['gain'].numpy()[ids].sum(0)]
    return totals,g.sum(0),byband,actual.sum(0),checks,sigma


def audit(root,work,mode,loan,trial=None):
    assert mode in ('formal','pilot')
    p=mode=='pilot'
    base=json.loads(load(work/f'loan76{mode}.json',loan))
    assert (base['mode'],base['version'],base['decision'],base['source'])==(mode,CODE,PIN,'new8')
    assert (base['policy'],base['refit'],base['center']['sha'],base['holdout'])==(POLICY,LOG,CENTER,HOLD)
    assert base['arms'][0]=='half' and base['count']==(4 if p else 288)
    if not p:
        a=json.loads(load(work/'twin76pilot.json',trial))
        assert a['loan']==base['trial'] and a['code']==CODE and a['max_error']<.001 and a['proofs']
        assert a['pilot'] and a['policy']==POLICY and a['refit']==MODEL
    records=iter(base['records'])
    totals=[]
    src=[]
    proofs=[]
    bygroup=[]
    raw=[]
    sigma=None
    for label,start in ([('Pilot',PILOT)] if p else FORMAL):
        n=4 if p else 96
        d,cards=locate(root,'Judge',label,n,VERSION,CODE)
        for i in range(start,start+n):
            pair=[]
            for rank in (0,1):
                rec=next(records)
                assert (rec['index'],rec['rank'],rec['gpu'])==(i,rank,cards[rank])
                b=load(d/f'fit-{i}-{rank}.pt',rec['file'])
                z=torch.load(io.BytesIO(b),map_location='cpu',weights_only=True)
                counts,g,v,m,proof,sd=validate(z,rec,p)
                pair.append(counts)
                proofs.extend(proof)
                src.append(g)
                bygroup.append(m)
                raw.append(v)
                if sd is not None:
                    if sigma is None:
                        sigma=sd
                    np.testing.assert_array_equal(sigma,sd)
            totals.append(np.sum(pair,axis=0))
    assert next(records,None) is None
    np.testing.assert_allclose(totals,np.array(base['measure'])[:,:8],rtol=2.e-11,atol=1.e-8)
    ms=np.stack(src).reshape(-1,2,2,4,4).sum(1)
    means=np.stack(raw).reshape(-1,2,5,6).sum(1)
    steps=np.stack(bygroup).reshape(-1,2,3).sum(1)
    assert (steps[:,0]>0).all() and (steps.sum(1)==means[:,:,0].sum(1)).all()
    assert bool(proofs)==p
    if p:
        assert {r['group'] for r in proofs if not r['both_zero']}==set(range(3))
    else:
        assert sigma.tolist()==a['sigma']
    held=slice(None) if p else slice(96,None)
    return dict(loan=loan,code=CODE,pilot=p,trial=trial,policy=POLICY,refit=MODEL,proofs=proofs,
                max_error=max((r['full_relative'] for r in proofs if not r['both_zero']),default=None),
                sigma=sigma.tolist(),counts=steps.tolist(),moments=means.tolist(),
                bands=bands(means[held].sum(0)),grams=ms.tolist(),parts=steps[held].sum(0).tolist(),
                stats=None if p else infer(np.array(base['measure']),ms))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(audit(*map(Path,sys.argv[1:3]),*sys.argv[3:]),indent=1,allow_nan=False))
