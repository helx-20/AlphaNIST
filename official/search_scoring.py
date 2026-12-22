"""Locked trial scoring and shared cluster resampling across trained policies."""
import json
import numpy as np
import torch

from actor_audit import exceed
from five import TASKS
from five_report import summarize
from state_risk import load,digest


SCREEN='3dab54f39b8247f86ef75a69f02b16b72c0799987c1f479ed7df41c41ce88f69'


def expected(cells,seed):
    g=torch.Generator().manual_seed(seed)
    result=[]
    for j in range(5):
        group=torch.where(cells%5==j)[0]
        result.append(group[torch.randint(len(group),(512,),generator=g)])
    return torch.cat(result).tolist()


def batch(a):
    x=np.asarray(a)
    assert x.shape==(8,2560)
    return x.reshape(8,5,512).transpose(1,0,2).reshape(5,4096)


def completion(clean,length):
    """Report early completions on the same full validation trajectories."""
    assert clean.dtype==np.bool_ and clean.shape==length.shape==(8,2560)
    assert length.dtype.kind in 'iu' and (length>=1).all() and (length<=375).all()
    out={str(t):batch(clean&(length<=t)).sum(1).tolist() for t in (100,200,350,375)}
    assert (np.diff(list(out.values()),axis=0)>=0).all()
    assert sum(out['375'])==int(clean.sum())
    return out


def audit(folder,seed,models):
    """Map stable labels to (evaluation file stem, verified checkpoint path)."""
    path=folder/'bank.pt'
    stamp=digest(path)
    assert (seed==8741)==(stamp==SCREEN)
    bank=load(path)
    cells=bank['cells'].long()
    assert cells.shape==(8192,) and torch.bincount(cells).shape==(35,)
    assert int(torch.bincount(cells).min())>0
    ids=[expected(cells,seed+i) for i in range(8)]
    tags=(cells[torch.tensor(ids)]//5).tolist()
    result={}
    outcomes={}
    initial=None
    assert len(models)==len({digest(model) for _,model in models.values()})
    for name,(stem,model) in models.items():
        q=folder/(stem+'.json')
        data=json.loads(q.read_text())
        assert data['bank']==stamp and data['info']==bank['info']
        assert data['horizon_steps']==375 and data['quick_per_task']==4096
        summary=summarize(data)
        assert summary==json.loads((folder/(stem+'-summary.json')).read_text())
        rows=data['trials']
        assert len(rows)==8
        sha=digest(model)
        for i,r in enumerate(rows):
            assert r['seed']==seed+i and r['model']==model.name and r['sha']==sha
            assert r['factor']==.9 and r['excluded']==0
            assert r['lane']==list(range(2560)) and r['slots']==ids[i] and r['tag']==tags[i]
            assert len(bytes.fromhex(r['initial']))==32
            assert len(r['task'])==len(r['length'])==2560
        signature=[(r['initial'],r['task'],r['names']) for r in rows]
        if initial is None:
            initial=signature
        assert initial==signature
        flags=np.array([r['outcome'] for r in rows])
        assert flags.shape==(8,2560,5) and np.isin(flags,[0,1]).all()
        unsafe=flags[:,:,:3].any(2)
        clean=~unsafe&(flags[:,:,3]==1)
        timeout=~unsafe&~clean
        length=np.array([r['length'] for r in rows])
        assert (flags[:,:,4][timeout]==1).all() and (length[timeout]==375).all()
        y=batch(clean).astype(np.int8)
        outcomes[name]=y
        by=y.sum(1).tolist()
        assert by==[summary['tasks'][k]['success'] for k in TASKS]
        assert abs(summary['macro']-y.mean())<1e-12
        counts=exceed(rows)
        assert counts['actions']==int(length.sum())
        result[name]=dict(sha=sha,record=digest(q),success=int(y.sum()),macro=float(y.mean()),
                          by_task=by,safety=batch(unsafe).sum(1).tolist(),timeout=batch(timeout).sum(1).tolist(),
                          completed_by=completion(clean,length),actions=counts['actions'],over_cap=counts['over_09'],
                          common_limit_rate=counts['over_09']/counts['actions'],
                          mean_success_steps=float(length[clean].mean()))
    slots=batch(ids)
    report=dict(bank=stamp,seed=seed,initial=[r[0] for r in initial],models=result,
                slots=[len(np.unique(s)) for s in slots])
    return report,outcomes,slots


def contrasts(matrix,slots,labels,reps=5000):
    """Bank x task x trial x contrast. Draw the very same clusters for all columns."""
    z=np.asarray(matrix,dtype=np.float64)
    ids=np.asarray(slots)
    assert z.ndim==4 and z.shape[:-1]==ids.shape and z.shape[1]==len(TASKS)
    assert len(labels)==len(set(labels))==z.shape[-1] and z.shape[0] in (1,4,5)
    assert np.isfinite(z).all() and (abs(z)<=1.).all() and ids.dtype.kind in 'iu' and ids.min()>=0
    assert reps>0 and reps%100==0
    rng=np.random.default_rng(7341)
    draws=np.zeros((5,reps,len(labels)))
    for bank,key in zip(z,ids,strict=True):
        for k,(table,index) in enumerate(zip(bank,key,strict=True)):
            distinct,inv=np.unique(index,return_inverse=True)
            n=np.bincount(inv)
            sums=np.stack([np.bincount(inv,weights=c) for c in table.T])
            for i in range(0,reps,100):
                pick=rng.integers(0,len(distinct),size=(100,len(distinct)))
                totals=n[pick].sum(1)
                for col,v in enumerate(sums):
                    draws[k,i:i+100,col]+=v[pick].sum(1)/totals
    draws*=100./len(z)
    estimate=z.mean(axis=(0,2))*100.
    def record(est,samples):
        return dict(pp=float(est),interval=np.percentile(samples,[2.5,97.5]).tolist())
    out={}
    for i,label in enumerate(labels):
        row={k:record(estimate[j,i],draws[j,:,i]) for j,k in enumerate(TASKS)}
        row['macro']=record(estimate[:,i].mean(),draws[:,:,i].mean(0))
        # Diagnostic only. Reuse the aligned task draws, never average interval endpoints.
        assert TASKS[-1]=='rj45' and len(TASKS)==5
        row['other_four']=record(estimate[:-1,i].mean(),draws[:-1,:,i].mean(0))
        assert abs(5*row['macro']['pp']-row['rj45']['pp']-4*row['other_four']['pp'])<1.e-10
        out[label]=row
    return out


def decide(net,interval):
    """Require a positive count in each independent training pair."""
    assert len(net)==2 and len(interval)==2 and interval[1]>=interval[0]
    return bool(min(net)>0 and interval[0]>0)


def confirmation(ys,slots):
    """Analyze the average of the two training-pair contrasts before resampling."""
    y={k:np.asarray(v,dtype=np.float64) for k,v in ys.items()}
    assert set(y)=={'start','c1','m1','c2','m2'}
    assert all(x.shape==slots.shape and np.isin(x,[0,1]).all() for x in y.values())
    assert slots.shape==(4,5,4096)
    a=y['m1']-y['c1']
    b=y['m2']-y['c2']
    net=[int(a.sum()),int(b.sum())]
    change=dict(pair1=a,pair2=b,pooled=(a+b)/2,
                method_vs_start=(y['m1']+y['m2'])/2-y['start'],
                ordinary_vs_start=(y['c1']+y['c2'])/2-y['start'])
    gap=contrasts(np.stack(list(change.values()),axis=-1),slots,list(change))
    avg=gap['pooled']['macro']
    assert abs(avg['pp']-100*sum(net)/(slots.size*2))<1e-10
    counts={k:dict(success=int(x.sum()),macro=float(x.mean()),
                   by_task=x.sum((0,2)).astype(int).tolist()) for k,x in y.items()}
    blocks=[]
    for i in range(4):
        arms=[]
        for delta in (a,b):
            won,lost=(int((delta[i]==s).sum()) for s in (1,-1))
            arms.append(dict(won=won,lost=lost,net=won-lost))
        blocks.append(arms)
    assert [sum(r[j]['net'] for r in blocks) for j in range(2)]==net
    omit=[100.*(sum(net)-sum(v['net'] for v in row))/(slots.size*1.5) for row in blocks]
    assert abs(float(np.mean(omit))-avg['pp'])<1.e-10
    return dict(trials_per_model=slots.size,net_success=net,models=counts,contrasts=gap,
                switches=blocks,omit_one_table_pp=omit,passed=decide(net,avg['interval']))
