"""Estimate local differences in failure yield using recorded rolling reset laws.

Run with PYTHONPATH pointing at the isolated rolling_build tree. The realized
policy, history, and times of starts are held fixed. This does not simulate
an alternative learning trajectory or supply a test-success contrast.
"""
import json
from pathlib import Path
import sys

import numpy as np
from online_starts import CAP,SPAN,FIELDS
from risk_bands import reference as band
from slot_prior import reference as prior
from search_trial import Trial
from state_risk import digest,load

NAMES=('actual','initial','previous','weaklong','uniform')
METRICS=('mass','steps','safety','timeout','mass2','fail2')


def aggregate(keys,dim,length,result):
    """All entries must be uncensored. Columns are starts, steps, safety and timeout."""
    assert len(keys)==len(length)==len(result) and keys.ndim==1
    assert ((keys>=0)&(keys<dim)).all()
    assert ((length>=1)&(length<=CAP)&(result>=1)&(result<=3)).all()
    return np.stack([np.bincount(keys,field,minlength=dim)
                     for field in (None,length,result==3,result==2)],axis=1)


def scores(block,w):
    n,t,s,u=block.T
    assert w.shape==n.shape and (w>0).all() and np.isfinite(w).all()
    z=w*w
    return np.array([(x*w).sum() for x in (n,t,s,u)]+[(z*n).sum(),(z*(s+u)).sum()])


def rates(a):
    n,t,s,u,b,c=map(float,a)
    f=s+u
    assert min(n,t,b)>0 and 0<=f<=n and n<=t<=CAP*n+1.e-6
    return dict(zip(METRICS,map(float,a)),failed=f,per10k=10000*f/t,
                safety_per10k=10000*s/t,timeout_per10k=10000*u/t,
                per_start=f/n,mean_length=t/n,ess=n*n/b,ess_failed=f*f/c if c else 0.)


def summary(a):
    assert a.shape==(len(NAMES),len(METRICS))
    out={k:rates(row) for k,row in zip(NAMES,a)}
    x=out['actual']
    assert x['mass']==x['mass2']==x['ess'] and x['failed']==x['fail2']
    for k in NAMES[1:]:
        z=out[k]
        z['actual_minus_per10k']=x['per10k']-z['per10k']
        assert z['ess']<=x['mass']+1.e-5 and z['ess_failed']<=x['failed']+1.e-5
    return out


def rank(cells,draw,ticks):
    """Rebuild every law. Assign rows by birth, not by where a trajectory finished."""
    c=cells.numpy().astype(np.int64)
    k=len(c)
    assert draw['proposal']=='rolling' and draw['half']==900*32 and draw['mix']==.5
    assert tuple(draw['fields'])==FIELDS
    borders=draw['boundaries']
    assert borders==[0,*range(SPAN+CAP,ticks+1,SPAN)]
    info=draw['band_info']
    versions=[info,*info['versions']]
    assert len(versions)==3
    changes=[v['first'] for v in versions[1:]]
    stop=ticks-CAP+1
    assert 0<changes[0]<changes[1]<stop and all(t in borders for t in changes)
    right=[*changes,stop]
    laws=draw['laws'].numpy()
    assert laws.shape==(len(borders),k) and (laws>0).all()
    p=.2/np.bincount(c%5)[c%5]
    np.testing.assert_allclose(laws[0],p,rtol=1.e-13,atol=1.e-16)

    rows=draw['rows'].numpy()
    end,_,slot,length,result,bits,_=rows.T
    born=end-length
    assert ((born>=0)&(end<=ticks)&(slot>=0)&(slot<k)).all()
    assert int(end.max())==ticks and (end[result==0]==ticks).all()
    law_id=np.searchsorted(borders,born,side='right')-1
    ratio_bits=(laws[0]/laws).astype(np.float32).view(np.int32)
    np.testing.assert_array_equal(bits,ratio_bits[law_id,slot])
    # All starts at t <= ticks-CAP could finish even with the full action budget.
    # A faster outcome cannot make a late start eligible.
    keep=born<stop
    extra=dict(excluded=int((~keep).sum()),excluded_complete=int(((~keep)&(result>0)).sum()))
    length,result=length[keep],result[keep]
    table=law_id[keep]
    slot=slot[keep].astype(np.int64)
    cohort=born[keep]//SPAN
    m=len(borders)
    observed=aggregate(table*k+slot,m*k,length,result).reshape(m,k,4)
    hist=aggregate(cohort*k+slot,(int(cohort.max())+1)*k,length,result).reshape(-1,k,4)
    assert len(hist)>=m-1
    assert observed[:,:,0].sum()==keep.sum()
    assert observed[:,:,1].sum()==length.astype(np.int64).sum()

    state=np.zeros((k,3))
    accum=np.zeros((3,len(NAMES),len(METRICS)))
    for j,t in enumerate(borders):
        version=int(np.searchsorted(changes,t,side='right'))
        if j==0:
            candidates=[p]*len(NAMES)
        else:
            n,l,s,u=hist[j-1].T
            state*=2.**(-50/900)
            state+=np.stack([l,n,s+u],1)
            def fixed(index):
                v=versions[index]
                return band(c,state,'rolling',dict(versions=[],groups=v['groups'],
                             probabilities=v['probabilities']),refresh=j)
            q=fixed(version)
            base=q if version==0 else fixed(0)
            prev=base if version<2 else fixed(1)
            candidates=[q,base,prev,prior(c,state,'weaklong'),p]
        np.testing.assert_allclose(candidates[0],laws[j],rtol=1.e-12,atol=1.e-15)
        for i,law in enumerate(candidates):
            np.testing.assert_allclose(np.bincount(c%5,law),.2,rtol=0,atol=1.e-12)
            same=i==0 or (version==0 and i in (1,2)) or j==0
            w=np.ones(k) if same else law/laws[j]
            accum[version,i]+=scores(observed[j],w)
    np.testing.assert_array_equal(accum[:,0,:4].sum(0),observed.sum((0,1)))
    np.testing.assert_allclose(accum[0,0],accum[0,1],rtol=1.e-12)
    np.testing.assert_allclose(accum[:2,1],accum[:2,2],rtol=1.e-12)
    return [0,*right],accum,extra


def run(root,updates):
    trial=Trial('rolling',66,updates)
    folder=trial.folder(root)
    proof=Path(trial.stem+'.json')
    path=Path(f'rollingAudit{updates}.json')
    audit=json.loads(path.read_bytes())
    report=json.loads(proof.read_bytes())
    assert audit['proof']==digest(proof) and audit['model']==report['model']['sha']
    assert report['solver_faults']==0 and report['updates']==updates and report['entropy']==.006
    assert report['stem']==audit['stem']==trial.stem and report['log']==digest(Path(trial.stem+'.log'))
    assert report['total']==audit['total']
    arrays=[]
    ranks=[]
    for seed,r in zip(trial.seeds,report['ranks'],strict=True):
        catalog=folder/f'catalog-{seed}.pt'
        log=folder/f'control-{seed}.pt'
        assert digest(catalog)==r['bank'] and digest(log)==r['record'] and r['seed']==seed
        bounds,raw,extra=rank(load(catalog)['cells'],load(log)['draw_summary'],updates*32)
        if arrays:
            assert bounds==first
        else:
            first=bounds
        ranks.append(dict(seed=seed,record=r['record'],stages=[summary(a) for a in raw],**extra))
        arrays.append(raw)
    assert len(arrays)==len(audit['effects'])==2
    for effects in audit['effects']:
        assert first[1:3]==[a['switch']['first'] for a in effects if a['version']]
        assert first[1:3]==[a['first']['first'] for a in effects if a['version']]
    combined=sum(arrays)
    assert combined[:,0,0].sum()+sum(x['excluded_complete'] for x in ranks)==report['total']['done']
    stages=[dict(start=first[i],stop=first[i+1],version=i,estimates=summary(a))
            for i,a in enumerate(combined)]
    return dict(stem=trial.stem,audit=digest(path),proof=digest(proof),cap=CAP,stop_exclusive=True,
                ranks=ranks,stages=stages,post_refresh=summary(combined[1:].sum(0)))


if __name__=='__main__':
    assert len(sys.argv)==3 and int(sys.argv[2]) in (128,6000)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))
