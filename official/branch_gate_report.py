"""Audit matched 8-step safety requests and paired continuation outcomes."""
import sys
from pathlib import Path
import json
import numpy as np
import torch
from matched import sha
from branch_gate import ARMS,WARM,PERIOD,ROUNDS,PER_TASK,COPIES
from fork_panel import FLAGS
from state_risk import load


def contrast(counts):
    """Resample contiguous 64-step windows, preserving all arms, tasks and siblings."""
    assert counts.shape==(ROUNDS,5,3)
    blocks=counts.reshape(ROUNDS//8,8,5,3).sum((1,2))
    idx=np.random.default_rng(68271).integers(0,len(blocks),size=(5000,len(blocks)))
    bootstrap=blocks[idx].sum(1)
    total=blocks.sum(0)
    assert total[0]>0
    out={}
    for i,k in enumerate(ARMS[1:],1):
        valid=bootstrap[:,0]>0
        ratio=bootstrap[valid,i]/bootstrap[valid,0]
        out[k]=dict(ratio=float(total[i]/total[0]),
                    interval=np.percentile(ratio,[2.5,97.5]).tolist(),
                    excluded_empty_controls=int((~valid).sum()),
                    ratio_at_least_two=bool(total[i]>=2*total[0]))
    return out


def slot_sensitivity(slots,unsafe):
    """Resample entire initial slots, including their repeated starts across all arms."""
    unique,ix=np.unique(slots,return_inverse=True)
    arm=np.tile(np.repeat(np.arange(3),PER_TASK),ROUNDS*5)
    assert arm.shape==ix.shape
    flat=3*ix+arm
    n=len(unique)
    counts=np.bincount(flat,minlength=3*n).reshape(n,3)*COPIES
    events=np.bincount(flat,weights=unsafe.sum(1),minlength=3*n).reshape(n,3)
    assert (counts.sum(0)==ROUNDS*5*PER_TASK*COPIES).all()
    rng=np.random.default_rng(19720)
    ratios=[]
    for _ in range(50):
        picks=rng.integers(0,n,size=(100,n))
        num=events[picks].sum(1)
        den=counts[picks].sum(1)
        use=(num[:,0]>0)&(den>0).all(1)
        rate=num[use]/den[use]
        ratios.append(rate[:,1:]/rate[:,0:1])
    ratios=np.concatenate(ratios)
    return dict(slots=n,resamples=len(ratios),
                intervals={k:np.percentile(ratios[:,j],[2.5,97.5]).tolist() for j,k in enumerate(ARMS[1:])})


def report(data,cells):
    cfg=data['cfg']
    assert cfg['arms']==list(ARMS) and cfg['flags']==list(FLAGS)
    assert cfg['period']==PERIOD and cfg['warmup']==WARM and cfg['rounds']==ROUNDS
    assert cfg['copies']==COPIES and cfg['count']==PER_TASK
    assert cfg['factor']==0 and cfg['horizon']==350 and cfg['n']==2560
    assert cfg['matching_material_rows']==cfg['reference_rows']>0
    m=ROUNDS*5*len(ARMS)*PER_TASK
    meta=data['meta']
    assert all(len(x)==m and torch.isfinite(x).all() for x in meta.values())
    slot=meta['slot'].long()
    assert ((slot>=0)&(slot<len(cells))).all() and torch.equal(cells[slot],meta['cell'])
    age=meta['age'].long()
    assert ((age>0)&(age<350)).all()
    assert ((meta['scores']>=0)&(meta['scores']<=1)).all()
    shape=(ROUNDS,5,len(ARMS),PER_TASK)
    assert ((meta['cell'].reshape(shape)%5)==torch.arange(5)[None,:,None,None]).all()
    assert (meta['tick'].reshape(shape)==(WARM+torch.arange(ROUNDS)*PERIOD)[:,None,None,None]).all()
    fan=meta['fan'].reshape(shape)
    assert (fan[:,:,0]==1).all() and torch.isin(fan[:,:,1:],torch.tensor([2,4,8])).all()
    pool=data['pool']
    assert pool.shape==(ROUNDS,5,3) and pool.min()>=PER_TASK
    n=pool[:,:,0]
    want=4*(n//100)+2*((3*n)//100)+n//10
    assert (pool[:,:,1:]==want[:,:,None]).all()
    for j in range(3):
        source=meta['source'].reshape(shape)[:,:,j].sort(-1).values
        assert ((source>=0)&(source<cfg['n'])).all()
        if j==0:
            assert (source.diff(dim=-1)>0).all()
    flags=data['flags']
    assert flags.shape==(m,COPIES,6) and flags.dtype==torch.bool
    assert flags.any(-1).all() and not flags[:,:,0].any()
    length,start,lane=(data[k] for k in ('length','start','lane'))
    assert length.shape==start.shape==lane.shape==(m,COPIES)
    assert (length>0).all() and (age[:,None]+length<=350).all()
    assert (start>=0).all() and (start%8==0).all() and (start==start[:,0:1]).all()
    assert (start+length<=data['ticks']).all() and ((lane>=0)&(lane<cfg['n'])).all()
    order=(lane*(data['ticks']+1)+start).flatten().argsort()
    lane,start,dur=[x.flatten()[order] for x in (lane,start,length)]
    assert ((lane[1:]!=lane[:-1])|(start[1:]>=start[:-1]+dur[:-1])).all()
    assert ((data['error']>=0)&(data['error']<=1e-4)).all()
    assert (data['spread']>0).all() and torch.isfinite(data['spread']).all()
    unsafe=flags[:,:,1:4].any(-1)
    timeout=~(unsafe|flags[:,:,4])
    assert (flags[:,:,5][timeout]&(age[:,None]+length==350)[timeout]).all()
    masks=dict(safety=unsafe,within5=unsafe&(length<=5),timeout=timeout)
    outcomes={k:v.reshape(*shape,COPIES).sum((-1,-2)).numpy() for k,v in masks.items()}
    arms={}
    for i,key in enumerate(ARMS):
        take=torch.arange(m).reshape(shape)[:,:,i].flatten()
        n=len(take)*COPIES
        d=dict(continuations=n,unique_sources=len(torch.unique(meta['tick'][take]*cfg['n']+meta['source'][take])),
               starts=len(torch.unique(meta['ticket'][take])),slots=len(slot[take].unique()),
               mean_age=float(age[take].double().mean()),steps=int(length[take].sum()))
        for name,x in outcomes.items():
            count=x[:,:,i].sum(0)
            d[name]=dict(count=int(count.sum()),rate=float(count.sum()/n),by_task=count.tolist(),
                         per_10000_steps=float(10000*count.sum()/d['steps']))
        arms[key]=d
    return dict(config=cfg,arms=arms,contrasts={k:contrast(outcomes[k]) for k in ('safety','within5')},
                safety_by_slot=slot_sensitivity(slot.numpy(),unsafe.numpy()),
                max_error=float(data['error'].max()),ticks=data['ticks'],signature=data['signature'])


def run(folder):
    result=folder/'gate.pt'
    d=load(result)
    cfg=d['cfg']
    reference=folder.parent/'forkMain/panel.pt'
    assert cfg['reference_panel']==sha(reference)
    assert cfg['run_seed']==cfg['seed']+300000
    for key,name in zip(ARMS[1:],('StableCause20','StableEqual20'),strict=True):
        assert cfg['score_sha'][key]==sha(folder.parents[1]/'rollouts'/(name+'.pt'))
    source=folder/'sources.pt'
    saved=load(source)
    assert saved['cfg']==cfg and saved['signature']==d['signature'] and torch.equal(saved['pool'],d['pool'])
    for k,v in d['meta'].items():
        assert torch.equal(v,saved['states'][k])
    del saved
    panel=load(reference)
    assert cfg['sha']==panel['cfg']['sha']
    return dict(gate_sha=sha(result),sources_sha=sha(source),**report(d,panel['bank']['cells']))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
