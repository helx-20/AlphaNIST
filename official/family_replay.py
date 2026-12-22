"""Age limits and fixed group corrections on unmodified frozen-policy streams.

First use the risk network's development bank to estimate relative risk on
frames with a request. In a separate uncapped stream, allocate with all live
lanes before restricting to complete starts. No environment is actually copied.
"""
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

import numpy as np
import torch

from cause_diagnostic import MESH
from cause_risk import network
from drift_plan import WARM,HORIZON,TICKS,LANES
from drift_report import check_stream
from drift_source import bindings
from score_capacity import accept
from score_split import scales
from search_trial import START,SAFETY
from start_groups import TASKS,TAGS,CELLS,group
from state_risk import digest,load
from trigger_clock import score

AGES=(1,8,16,32)
BINS=(1,6,17,33,65,129,351)
SHRINK=8.
DIVISOR=4
PANEL=(53000,54000,59000)


def fit(cell,length,safe,prob,cut):
    """Each episode with a request contributes one mean score and one outcome."""
    assert len(cell)==len(length)==len(safe) and np.all(length>=1)
    assert len(prob)==length.sum() and np.all((prob>=0)&(prob<=1))
    assert np.isin(safe,[0,1]).all()
    idx=np.repeat(np.arange(len(cell)),length)
    age=np.arange(len(idx))-(length.cumsum()-length)[idx]
    good=(age>0)&(prob.astype(float)/1.5>=np.asarray(cut)[cell[idx]%5])
    size=np.bincount(idx[good],minlength=len(cell))
    avg=np.bincount(idx[good],weights=prob[good],minlength=len(cell))/np.maximum(1,size)
    any_good=size>0
    predicted=group(cell,avg)
    events=group(cell,any_good*safe).astype(int)
    factor=np.clip(np.sqrt((events+SHRINK)/(predicted+SHRINK)),.5,2.)
    return dict(starts=group(cell).tolist(),requested=group(cell[any_good]).tolist(),
                predicted=predicted.tolist(),actual=events.tolist(),factor=factor.tolist())


def reference(root):
    cfg,_,panel,parent,nets=bindings(root,53000)
    ref=load(parent)['summary']
    folder=parent.with_name(ref['records'][1]['folder'])
    assert cfg['sha']==ref['sha']==START and digest(nets[1])==SAFETY
    valid=score(folder,ref,[network(nets[1],ref)],1)
    meta=json.loads((folder/'index.json').read_text())
    assert tuple(meta['info']['tags'])==TAGS
    bank=load(folder/'bank.pt')
    diag=load(panel)['bank']
    def states(d):
        x=d['state'].numpy()
        assert np.isfinite(x).all()
        return {(int(t),a.tobytes()) for t,a in zip(d['cells'].numpy()%5,x,strict=True)}
    assert states(bank).isdisjoint(states(diag))
    cell=bank['cells'].numpy()[valid['slot']]
    assert np.array_equal(np.asarray(MESH)[cell%5],valid['task'])
    assert np.array_equal(cell//5,np.concatenate([r['tag'] for r in meta['trials']]))
    assert all(r['factor']==.9 for r in meta['trials'])
    return dict(bank=valid['bank'],panel=cfg['panel'],risk=SAFETY,
                **fit(cell,valid['length'],valid['safety'],valid['prob'][0],scales()))


def allocate(cell,age,prob,cut,min_age,begin):
    """Every natural source carries unit mass. Break equal priorities by lane id."""
    assert cell.shape==age.shape==prob.shape and 1<=min_age and 0<=begin<len(cell)
    assert np.all((prob>=0)&(prob<=1)) and np.all((cell>=0)&(cell<CELLS))
    task=cell%5
    v=np.zeros_like(age,dtype=np.int8)
    free=np.zeros(5,dtype=np.int64)
    for t in range(begin,len(v)):
        room=np.bincount(task[t,age[t]==0],minlength=5)//DIVISOR
        free+=room
        live=np.flatnonzero((age[t]>=min_age)&(prob[t]/1.5>=cut[task[t]]))
        for k in np.flatnonzero(room):
            j=live[task[t,live]==k]
            if len(j):
                v[t,j]=accept(prob[t,j],int(room[k]),cut[k])[1]-1
    assert (v[age<min_age]==0).all() and 0<=v.min() and v.max()<=7
    used=group(cell[v>0],v[v>0]).astype(int).reshape(-1,5).sum(0)
    assert (used<=free).all()
    return v,dict(available=free.tolist(),used=used.tolist(),idle=(free-used).tolist())


def cohort(x,cell,begin,horizon):
    root,slot,age,done,fail,safe=np.moveaxis(x,-1,0)
    start=np.arange(len(x))[:,None]-age
    keep=(start>=begin)&(start<=len(x)-horizon)
    t,j=np.nonzero(keep&(done==1))
    ids=root[t,j]
    assert len(ids)==len(np.unique(ids))==np.sum(keep&(age==0))
    assert np.array_equal(root[start[t,j],j],ids)
    assert int((1+age[t,j]).sum())==int(keep.sum())
    lookup=np.full(int(root.max())+1,-1,dtype=np.int64)
    lookup[ids]=np.arange(len(ids))
    s=safe[t,j]>0
    modes=dict(early=s&(age[t,j]<5),late=s&(age[t,j]>=5),
               timeout=fail[t,j]>safe[t,j],success=fail[t,j]==0)
    assert np.all(sum(mask.astype(int) for mask in modes.values())==1)
    assert np.all(age[t,j][modes['timeout']]==horizon-1)
    code=cell[t,j]
    totals={k:group(code[m]).tolist() for k,m in modes.items()}

    def summarize(v,control=None):
        u,b=np.nonzero(keep&(v>0))
        q=lookup[root[u,b]]
        assert np.all(q>=0) and np.array_equal(j[q],b)
        assert np.array_equal(cell[u,b],code[q]) and np.array_equal(slot[t[q],b],slot[u,b])
        rem=t[q]-u+1
        assert np.all((rem>=1)&(rem<=horizon)) and np.array_equal(rem,age[t[q],b]+1-age[u,b])
        nearest=np.full(len(ids),horizon+1)
        first=np.zeros(len(ids),dtype=np.int64)
        np.minimum.at(nearest,q,rem)
        np.maximum.at(first,q,rem)
        selected=first>0
        assert np.array_equal(selected,nearest<=horizon)
        old=selected if control is None else control
        def leads(a):
            bins=np.histogram(a,BINS)[0]
            assert int(bins.sum())==len(a)
            return dict(hist=bins.tolist(),median=float(np.median(a)) if len(a) else None)
        detail={}
        for kind,m in modes.items():
            hit=m&selected
            row=dict(selected=group(code[hit]).tolist(),gained=group(code[hit&~old]).tolist(),
                     lost=group(code[m&old&~selected]).tolist(),within5=group(code[hit&(nearest<=5)]).tolist())
            for k in (14,34):
                mask=hit&(code==k)
                row[TAGS[k//5]]=dict(first=leads(first[mask]),nearest=leads(nearest[mask]),
                                     added_first=leads(first[mask&~old]),added_nearest=leads(nearest[mask&~old]))
            detail[kind]=row
        return dict(copies=group(code[q],v[u,b]).astype(int).tolist(),
                    frames=group(code[q]).tolist(),outcomes=detail),selected
    return totals,summarize


def replay(root,it,ref):
    cfg,model,panel,_,_=bindings(root,it)
    source=root/'balanced20'/f'drift{it}'/'sources.pt'
    d=load(source)
    assert cfg==d['cfg'] and digest(model)==cfg['sha'] and cfg['panel']==ref['panel']
    assert cfg['score_sha']['equal']==ref['risk'] and cfg['cap']==0.
    check_stream(d,load(panel)['bank']['cells'].long())
    x=d['tape'].numpy()
    slot,age=x[:,:,1],x[:,:,2]
    assert age.shape==(TICKS,LANES)
    cell=d['cells'].numpy()[slot]
    totals,summarize=cohort(x,cell,WARM,HORIZON)
    runs={}
    control=None
    for label in ('raw','adjusted'):
        prob=d['stream'].numpy().astype(float)
        if label=='adjusted':
            prob=np.minimum(1.,prob*np.asarray(ref['factor'])[cell])
        for a in AGES:
            v,cost=allocate(cell,age,prob,np.array(scales()),a,WARM)
            row,selected=summarize(v,control)
            if control is None:
                control=selected
            runs[f'{label}{a}']=dict(flow=cost,**row)
    return dict(policy=cfg['sha'],source=digest(source),totals=totals,runs=runs)


def run(root):
    torch.set_num_threads(2)
    ref=reference(root)
    return dict(dev=ref,tasks=list(TASKS),groups=list(TAGS),ages=list(AGES),divisor=DIVISOR,
                shrink=SHRINK,bins=list(BINS),cut=scales(),first=WARM,last=TICKS-HORIZON,
                streams={str(i):replay(root,i,ref) for i in PANEL})


if __name__=='__main__':
    with redirect_stdout(sys.stderr):
        report=run(Path(sys.argv[1]))
    print(json.dumps(report,separators=(',',':'),allow_nan=False))
