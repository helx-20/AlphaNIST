"""Opportunity bound for one fractional thinning of a single surviving branch."""
import json,sys,io
from hashlib import sha256
from pathlib import Path
import torch
import numpy as np
from stream_read import locate
from stream_order import CLOCK,FIRST
from cut_report import CODE,FORMAL,PILOT,evidence
from stop_report import check
from stream_stats import normalize
from stop_stats import CAPS
from stream_evidence import METRICS

K=1.5-np.sqrt(2.)
SEED=8025130


def remaining(s,when,used):
    assert s.dtype.kind==when.dtype.kind==used.dtype.kind=='i'
    assert s.shape==(len(when),2) and used.shape==(len(s),3,2)
    assert (s>=1).all() and (s<=342).all() and np.isin(when,CLOCK).all()
    limit=(32-when%32)[:,None]+32*np.arange(3)
    np.testing.assert_array_equal(used,np.minimum(limit[:,:,None],s[:,None,:]))
    left=s[:,None,:]-used
    one=(left>0).sum(2)==1
    first=one&(one.cumsum(1)==1)
    assert (first.sum(1)<=1).all()
    h=left.sum(2)*first
    assert np.array_equal(h.sum(1),np.max(left.sum(2)*one,axis=1))
    return h


def one(z,rec):
    panels=[p for p in z['panels'] if p['t']>=FIRST]
    assert tuple(p['t'] for p in panels)==CLOCK
    t=np.concatenate([np.full(len(p['use']),p['t'],dtype=np.int64) for p in panels])
    selected=np.concatenate([p['use'].numpy() for p in panels])
    assert selected.dtype==bool and selected.shape==(rec['union'],4)
    np.testing.assert_array_equal(selected.sum(0),rec['counts'])
    s=z['steps'].numpy()
    h=remaining(s,t,z['spent'].long().numpy())
    assert (h>0).sum()<=len(s)
    parts=[]
    for i in (2,3):
        mask=selected[:,i]
        v=h[mask]
        r=z['residual'].numpy()[mask]
        # The per-event cost of any eligible single tail is at most the original full pair.
        assert (v.sum(1)<=s[mask].sum(1)).all()
        assert np.isfinite(r).all()
        # Even a signed residual can be bounded from below over all three admissible choices.
        worst=np.minimum(0.,np.where((v>0)[:,:,None],r,0.).min(1))
        safe=np.minimum(0.,r.min(1))
        assert (safe<=worst).all()
        parts.append(np.r_[mask.sum(),(v>0).sum(0),v.sum(0),s[mask].sum()*.5,z['gain'].numpy()[mask].sum(0),safe.sum(0)])
    return np.stack(parts)


def values(y):
    assert y.shape[-1]==41 and np.isfinite(y).all()
    a=y[...,:17]
    x=normalize(a)
    c=x[...,0]
    v=x[...,1:3]
    z=y[...,17:].reshape(*y.shape[:-1],2,12)
    rcost=z[...,4:7].sum(-1)/a[...,4,None]
    full=z[...,7:10]/a[...,4,None,None]
    low=z[...,10:12]/a[...,4,None,None]
    assert (z[...,:8]>=0).all() and (low<=0).all() and (v>0.).all()
    np.testing.assert_allclose(x[...,9:].reshape(full.shape),full,rtol=1.e-10,atol=1.e-8)
    assert (v[...,None,:]-full[...,1:]+low>0).all()
    assert (rcost<=2*full[...,0]+1.e-9).all()
    ratios=((1.+full[...,0]/c[...,None])[...,None]*(1.-full[...,1:]/v[...,None,:]))
    rel=K*rcost/c[...,None]
    b=np.concatenate((rel[...,None],rel[...,None]*ratios),-1)
    return b,ratios


def calculate(a,rows,reps=10000):
    assert a.shape==(len(rows),17) and rows.shape==(len(a),2,12)
    assert len(a) in (4,288)
    y=np.concatenate((a,rows.reshape(len(a),-1)),1)
    z=y[96:] if len(a)==288 else y
    n=z.sum(0)
    summary=lambda v:dict(bound=values(v)[0].tolist(),ratio=values(v)[1].tolist(),ref=int(v[0]),
                 births=int(v[4]),cost=float(v[1]/v[0]),counts=v[17:].reshape(2,12)[:,:7].astype(int).tolist())
    ans=dict(all=summary(y.sum(0)),held=summary(n),intervals=None)
    if len(a)==4:
        return ans
    rng=np.random.default_rng(SEED)
    held=z.reshape(2,96,41)
    estimates=[]
    for i in range(0,reps,250):
        w=rng.multinomial(96,np.full(96,1/96.),size=(min(250,reps-i),2))
        b,_=values(np.einsum('bji,jik->bk',w.astype(float),held,optimize=True))
        estimates.append(b)
    base=values(n)[0]
    boot=np.vstack(estimates)
    dev=boot.std(0,ddof=1)
    assert np.isfinite(boot).all() and (dev>1.e-14).all()
    crit=float(np.quantile((abs(boot-base)/dev).max((1,2)),.95))
    ans['intervals']=dict(seed=SEED,reps=reps,critical=crit,se=dev.tolist(),
                          joint=np.stack((base-crit*dev,base+crit*dev),-1).tolist())
    return ans


def run(jobs,work,mode,sig,prior):
    p=mode=='pilot'
    assert p==(prior=='-') and mode in ('pilot','formal')
    d=evidence(work/('cut80'+mode+'.json'),sig)
    check(d,mode,None if p else prior)
    if not p:
        check(evidence(work/'cut80pilot.json',prior),'pilot',None)
    n=4 if p else 96
    records=iter(d['records'])
    rows=[]
    for label,start in ([('Pilot',PILOT)] if p else FORMAL):
        folder,cards=locate(jobs,'Judge',label,n,'fz32',CODE)
        for i in range(start,start+n):
            z=[]
            for rank in (0,1):
                r=next(records)
                assert (r['index'],r['rank'],r['gpu'])==(i,rank,cards[rank])
                b=(folder/f'fit-{i}-{rank}.pt').read_bytes()
                assert sha256(b).hexdigest()==r['file']
                x=torch.load(io.BytesIO(b),map_location='cpu',weights_only=True)
                z.append(one(x,r))
            rows.append(np.sum(z,0))
    assert next(records,None) is None
    h=np.stack(rows)
    a=np.asarray(d['measure'])
    expected=a[:,11:17].reshape(len(a),2,3)
    np.testing.assert_allclose(h[:,:,7:10],expected,rtol=1.e-10,atol=1.e-8)
    ans=calculate(a,h)
    return dict(source=sig,mode=mode,code=CODE,prior=d['trial'],caps=CAPS,metrics=METRICS,
                constant=K,rows=h.tolist(),**ans)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(*map(Path,sys.argv[1:3]),*sys.argv[3:]),indent=1,allow_nan=False))
