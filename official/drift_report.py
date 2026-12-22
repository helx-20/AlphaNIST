"""Audit the frozen risk probe against the source trace and the replay ledger."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

from cause_risk import network
from drift_plan import CLOCK,COPIES,COUNT,HORIZON,LANES,ROUNDS,SEED,TICKS,WARM,plan
from drift_source import bindings
from drift_stats import describe
from score_capacity import estimate
from state_risk import digest,load


def check_stream(d,catalog):
    tape=d['tape'].long()
    assert tape.shape==(TICKS,LANES,6)
    ticket,slot,age,done,failed,safety=tape.unbind(2)
    assert not age[0].any() and ((age>=0)&(age<HORIZON)).all()
    assert ((safety>=0)&(safety<=failed)&(failed<=done)&(done<=1)).all()
    assert torch.equal(age[1:],(age[:-1]+1)*(1-done[:-1]))
    assert ((age+1==HORIZON)|~(failed>safety)).all()
    assert torch.equal(ticket[1:]!=ticket[:-1],done[:-1].bool())
    assert ((slot>=0)&(slot<len(catalog))).all()
    fresh=age==0
    roots=ticket[fresh]
    assert torch.equal(roots.sort().values,torch.arange(len(roots)))
    assert d['starts']==len(roots)+int(done[-1].sum())
    book=torch.empty(len(roots),dtype=torch.long)
    book[roots]=slot[fresh]
    assert torch.equal(book[ticket],slot)
    assert torch.equal(catalog,d['cells'])
    task=catalog[slot]%5
    stream=d['stream']
    assert stream.shape==ticket.shape and ((stream>=0)&(stream<=1)).all()
    times=WARM+torch.arange(ROUNDS)*CLOCK
    scores=d['scores']
    assert torch.equal(scores[:,:,1],stream[times])
    p=plan(task[times].numpy(),age[times].numpy(),scores.numpy())
    for k,v in p.items():
        assert np.array_equal(d[k].numpy(),v),k
    used=p['pools'].min(2)>0
    assert not np.any(p['assigned'][:,age[times].numpy()==0])
    rows=d['tickets'].long()
    i=times[rows[:,1]],rows[:,3]
    rt,sl,ag=ticket[i],slot[i],age[i]
    assert (ag>0).all() and torch.equal(catalog[sl]%5,rows[:,2])
    saved=d['states']
    assert torch.equal(saved['age'],ag) and torch.equal(saved['slot'],sl)
    assert torch.equal(saved['cell'],catalog[sl])
    assert all(len(v)==len(rows) and torch.isfinite(v).all() for v in saved.values())
    sweep=Path(__file__).with_name('scoreSweep53.json')
    assert digest(sweep)=='9fe031f7149246b4fb5b360f0766848125a4a39eddd38d072a375b7620845dfc'
    capacities=json.loads(sweep.read_text())['chosen']['scales']
    region=slice(WARM,WARM+CLOCK*ROUNDS)
    summary=dict(steps=TICKS*LANES,actual_starts=len(roots),completed=int(done.sum()),
                 safety=int(safety.sum()),timeout=int((failed-safety).sum()),
                 matched_cells=int(used.sum()),empty_cells=np.argwhere(~used).tolist(),
                 equal_ticket_count=int(d['assigned'][2].sum()),
                 capacity_without_repeat_splits=estimate(task[region].numpy(),age[region].numpy(),
                                                        stream[region].numpy(),capacities))
    assert len(rows)==4*int(used.sum())*COUNT+3*summary['equal_ticket_count']
    return rt,sl,ag,summary


@torch.inference_mode()
def check_scores(d,parent,weights):
    summary=load(parent)['summary']
    saved=d['states']
    cloud=saved['obs_perception'].reshape(-1,768,3)[:,::16].flatten(1)
    x=torch.cat((saved['obs_policy'],cloud),1).float()
    r,l=d['tickets'][:,[1,3]].long().T
    errors=[]
    for j,w in enumerate(weights):
        net=network(w,summary)
        val=torch.cat([net(batch).softmax(1)[:,1] for batch in x.split(2048)])
        ref=d['scores'][r,l,j]
        delta=float((val-ref).abs().max())
        assert delta<2e-4,delta
        errors.append(delta)
    return errors


def check_replay(z,age):
    m=len(age)
    assert z['flags'].shape==(m,COPIES,6) and z['flags'].dtype==torch.bool
    flags=z['flags']
    assert flags.any(-1).all() and not flags[:,:,0].any()
    length,start,lane=(z[k] for k in ('length','start','lane'))
    assert length.shape==start.shape==lane.shape==(m,COPIES)
    assert (length>0).all() and (age[:,None]+length<=HORIZON).all()
    assert (start>=0).all() and (start%8==0).all() and (start==start[:,0:1]).all()
    assert (start+length<=z['ticks']).all() and ((lane>=0)&(lane<LANES)).all()
    order=(lane*(z['ticks']+1)+start).flatten().argsort()
    a,b,c=[x.flatten()[order] for x in (lane,start,length)]
    assert ((a[1:]!=a[:-1])|(b[1:]>=b[:-1]+c[:-1])).all()
    error=z['error']
    assert error.shape==length.shape and ((error>=0)&(error<=1e-4)).all()
    assert z['spread'].shape==(m,) and (z['spread']>0).all() and torch.isfinite(z['spread']).all()
    unsafe=flags[:,:,1:4].any(-1)
    timeout=~(unsafe|flags[:,:,4])
    assert (flags[:,:,5][timeout]&(age[:,None]+length==HORIZON)[timeout]).all()
    return length,unsafe,timeout


def run(root,it):
    cfg,model,panel,parent,weights=bindings(root,it)
    folder=root/'balanced20'/f'drift{it}'
    source=folder/'sources.pt'
    gate=folder/'gate.pt'
    d=load(source)
    z=load(gate)
    assert cfg==d['cfg']==z['cfg'] and z['source']==digest(source)
    assert d['signature']==z['signature'] and len(d['signature'])==64
    assert cfg['sha']==digest(model) and cfg['seed']==SEED
    rt,slot,age,trace=check_stream(d,load(panel)['bank']['cells'].long())
    errors=check_scores(d,parent,weights)
    length,unsafe,timeout=check_replay(z,age)
    result=describe(d['tickets'].numpy(),rt.numpy(),slot.numpy(),age.numpy(),
                    length.numpy(),unsafe.numpy(),timeout.numpy())
    return dict(config=cfg,sources=z['source'],replay=digest(gate),ticks=z['ticks'],
                original_signature=z['signature'],original=trace,max_error=float(z['error'].max()),
                score_check_max_abs=errors,**result)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),allow_nan=False,indent=2))
