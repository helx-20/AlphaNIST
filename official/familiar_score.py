"""Descriptive generalization contrast on the six continuation catalogs."""
import json
from pathlib import Path
import sys

import numpy as np

from decay_design import ARMS,PAIRS,grid
from familiar_data import BANKS,STAMP,WORKERS,endpoint,folder,manifest,prepare
from five import TASKS
from search_scoring import audit
from state_risk import digest


CASES=('long-ordinary','history-ordinary','long-history')


def draw(data,slots,reps):
    """Resample a slot together for all nine endpoints within its task and table."""
    assert data.shape==(*slots.shape,len(ARMS),2)
    assert np.isfinite(data).all() and np.all((data>=0)&(data<=1))
    assert slots.dtype.kind in 'iu' and slots.min()>=0
    assert slots.shape[:2]==(6,5) and slots.shape[2]>0 and reps>0 and reps%100==0
    rng=np.random.default_rng(7341)
    at=np.zeros((reps,len(ARMS)*2))
    for bank,key in zip(data,slots,strict=True):
        for table,index in zip(bank,key,strict=True):
            ids,back=np.unique(index,return_inverse=True)
            n=np.bincount(back)
            total=np.stack([np.bincount(back,weights=a) for a in table.reshape(len(index),-1).T])
            for i in range(0,reps,100):
                pick=rng.integers(0,len(ids),size=(100,len(ids)))
                denom=n[pick].sum(1)
                for j,sums in enumerate(total):
                    at[i:i+100,j]+=sums[pick].sum(1)/denom
    return at.reshape(reps,len(ARMS),2)*(100./30)


def describe(est,samples):
    a,b=est
    sub=samples[:,0]-samples[:,1]
    def row(point,d):
        return dict(pp=float(point),interval=np.percentile(d,[2.5,97.5]).tolist())
    return dict(own=row(a,samples[:,0]),other=row(b,samples[:,1]),gap=row(a-b,sub))


def compute(ys,slots,reps=5000):
    assert set(ys)==set(grid())
    assert len(slots)==len(BANKS) and slots.ndim==3
    assert all(y.shape==slots.shape and np.isin(y,[0,1]).all() for y in ys.values())
    home=np.repeat(np.arange(3),2)
    own=(home[:,None]==np.arange(3)[None,:])
    assert np.all(own.sum(0)==2) and np.all(own.sum(1)==1)
    scores={}
    cols=[]
    for arm in ARMS:
        y=np.stack([ys[arm+str(s)] for s in PAIRS],-1).astype(np.int8)
        a=np.sum(y*own[:,None,None,:],-1)
        b=y.sum(-1)-a
        cols.append(np.stack([a,b*.5],-1))
        by_bank=y.sum((1,2))
        scores[arm]=dict(success=by_bank.tolist(),
                         own_counts=np.sum(by_bank*own,axis=0).tolist(),
                         other_counts=np.sum(by_bank*(~own),axis=0).tolist())
    data=np.stack(cols,-2)
    avg=data.mean((0,1,2))*100.
    sampled=draw(data,slots,reps)
    counts=slots.size
    for j,arm in enumerate(ARMS):
        r=scores[arm]
        assert abs(avg[j,0]-100.*sum(r['own_counts'])/counts)<1e-10
        assert abs(avg[j,1]-50.*sum(r['other_counts'])/counts)<1e-10
        r.update(describe(avg[j],sampled[:,j]))
    deltas={}
    for case in CASES:
        first,second=case.split('-')
        i,j=ARMS.index(first),ARMS.index(second)
        q=describe(avg[i]-avg[j],sampled[:,i]-sampled[:,j])
        net=np.subtract(scores[first]['success'],scores[second]['success'])
        me=np.sum(net*own,axis=0)
        out=np.sum(net*(~own),axis=0)
        pair_pp=(me-out*.5)*300./counts
        bank_pp=(net[own]-net[~own].reshape(6,2).mean(1))*600./counts
        assert max(abs(q['gap']['pp']-x.mean()) for x in (pair_pp,bank_pp))<1e-10
        q.update(by_pair_pp=pair_pp.tolist(),by_bank_pp=bank_pp.tolist(),
                 net_own=me.tolist(),net_other=out.tolist(),net=net.tolist())
        deltas[case]=q
    return dict(trials_per_bank=counts//6,own_trials=counts,other_trials=2*counts,
                reps=reps,scores=scores,contrasts=deltas)


def log_check(key,b,score,training,path):
    s=b['seed']
    log=Path(f'familiar-{s}-{key}.log')
    lines=log.read_text().splitlines()
    assert not any(('Traceback' in x or 'Error:' in x or 'SOLVER_FAULT' in x) for x in lines)
    assert sum(x.startswith('EVAL_DONE 2560 ') for x in lines)==8
    start,=[x.split() for x in lines if x.startswith('FAMILIAR_EVAL ')]
    assert start[1:]==[key,str(s),str(b['gpu']),training['model'],training['log'],b['bank'],STAMP,
                       digest(Path(__file__).with_name('evaluate.py'))]
    assert score['sha']==training['model']
    summary=digest(path/(key+'-summary.json'))
    assert lines[-1]==f"FAMILIAR_VERIFIED {key} {s} {score['record']} {summary}"
    return dict(log=digest(log),summary=summary)


def run(root):
    plan=manifest()
    assert plan==prepare(root) and tuple(plan['estimands'])==CASES
    training={}
    models={}
    for k,t in grid().items():
        r,path,coverage=endpoint(root,k)
        models[k]=(k,path)
        training[k]=dict(report=digest(Path(t.stem+'.json')),model=digest(path),log=r['log'],
                         steps=r['total']['steps'],exposure=coverage)
    evaluation=[]
    for b,seed,worker in zip(plan['catalogs'],BANKS,WORKERS,strict=True):
        f=folder(root,seed)
        q,y,s=audit(f,seed,models)
        assert q['bank']==b['bank'] and b['seed']==seed and b['worker']==worker
        assert s.shape==(5,4096)
        q['checks']={k:log_check(k,b,v,training[k],f) for k,v in q['models'].items()}
        evaluation.append((q,y,s))
    reports,ys,slots=zip(*evaluation,strict=True)
    results={k:np.stack([y[k] for y in ys]) for k in models}
    return dict(plan=STAMP,training=training,evaluations=list(reports),tasks=list(TASKS),
                **compute(results,np.stack(slots)))


if __name__=='__main__':
    assert len(sys.argv)==2
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
