"""Post hoc diagnostic of first-action ranking and repeat failures on natural starts."""
from pathlib import Path
import json
import sys

import numpy as np
from drift_hits import opportunities
from drift_plan import WARM,CLOCK,HORIZON
from drift_report import check_stream
from drift_source import bindings
from five import TASKS
from score_split import scales
from state_risk import digest,load


def repeat(slot,chosen,events):
    """Ordered index / other-attempt pairs. Every index is excluded from its own outcomes."""
    assert slot.ndim==1 and slot.shape==chosen.shape and chosen.dtype==bool and (slot>=0).all()
    n=np.bincount(slot)
    h=np.bincount(slot[chosen],minlength=len(n))
    count=int(h.sum())
    total=int(h@(n-1))
    eligible=h*(n>=2)
    rest={}
    for name,k in events.items():
        assert k.shape==slot.shape and k.dtype==bool
        y=np.bincount(slot[k],minlength=len(n))
        pairs=int(h@y-(k&chosen).sum())
        assert 0<=pairs<=total
        use=chosen&(n[slot]>1)
        by_index=(y[slot[use]]-k[use].astype(int))/(n[slot[use]]-1)
        rest[name]=dict(other_hits=pairs,by_pair=pairs/total if total else None,
                        by_index=float(by_index.mean()) if len(by_index) else None)
    same=int(h@(h-1))
    return dict(events=count,slots=int((h>0).sum()),maximum=int(h.max()),
                same_slot_pair_rate=same/(count*(count-1)) if count>1 else None,
                events_with_peers=int(eligible.sum()),other_attempts=total,peers=rest)


def rank(x):
    """Descending competition rank, reporting the inclusive range of each tie."""
    assert x.ndim==1 and len(x) and np.isfinite(x).all()
    ref=np.sort(-x)
    return np.searchsorted(ref,-x,side='left')+1,np.searchsorted(ref,-x,side='right')


def summaries(tape,task,scores,extra,first,horizon):
    root,slots,age,done,failed,safety=np.moveaxis(tape,-1,0)
    assert scores.shape==age.shape==task.shape and (age>=0).all()
    end,lane=np.nonzero((done==1)&(np.arange(len(age))[:,None]-age>=first)&
                         (np.arange(len(age))[:,None]-age<=len(age)-horizon))
    start=end-age[end,lane]
    assert len(start)==(age[first:len(age)-horizon+1]==0).sum()
    assert np.array_equal(root[start,lane],root[end,lane])
    assert (age[start,lane]==0).all() and len(np.unique(root[start,lane]))==len(start)
    slot=slots[start,lane]
    outcome=safety[end,lane]==1
    events=dict(first=outcome&(start==end),later=outcome&(start<end),
                timeout=failed[end,lane]>safety[end,lane],success=failed[end,lane]==0)
    assert np.all(sum(v.astype(int) for v in events.values())==1)
    x=scores[start,lane]
    cohort={}
    for j,k in enumerate(TASKS):
        use=task[start,lane]==j
        a=slot[use]
        signs={q:v[use] for q,v in events.items()}
        lo,hi=rank(x[use])
        top=len(a)//10
        assert top>0
        rec=dict(n=len(a),distinct=int(len(np.unique(a))),tenth=top,first_slots=[])
        for key in ['first','later']:
            mask=signs[key]
            r=repeat(a,mask,signs)
            bound=lambda v: [int(v.min()),int(v.max())] if len(v) else []
            r.update(top_inclusive=int((lo[mask]<=top).sum()),top_strict=int((hi[mask]<=top).sum()),
                     rank_range=bound(lo[mask]),tie_end_range=bound(hi[mask]))
            if key=='first':
                r.update(ranks=sorted(lo[mask].tolist()),ties=sorted(hi[mask].tolist()))
                for s in np.unique(a[mask]):
                    rec['first_slots'].append(dict(slot=int(s),starts=int((a==s).sum()),
                        **{q:int(((a==s)&v).sum()) for q,v in signs.items()}))
            else:
                # Use only positive-age decisions from this episode, including the terminal one.
                u=use&events[key]
                back=end[u,None]-np.arange(5)[None,:]
                ids=lane[u,None]
                valid=back>start[u,None]
                assert valid[:,0].all()
                window=np.where(valid,scores[back.clip(min=0),ids],-1)
                request=(window.max(1).astype(float)/1.5>=scales()[j])
                for mode,v in extra.items():
                    hit=(valid&(v[back.clip(min=0),ids]>0)).any(1)
                    if mode=='score_request':
                        assert np.array_equal(request,hit)
                    r[mode]=int(hit.sum())
                r.update(peak_p10_p50_p90=(np.quantile(window.max(1),[.1,.5,.9]).tolist() if u.any() else []),
                         positive_decisions=int(valid.sum()))
            rec[key]=r
        cohort[k]=rec
    return cohort


def run(root,it):
    cfg,_,panel,_,_=bindings(root,it)
    source=root/'balanced20'/f'drift{it}'/'sources.pt'
    d=load(source)
    assert d['cfg']==cfg
    check_stream(d,load(panel)['bank']['cells'].long())
    x=d['tape'].numpy()
    scores=d['stream'].numpy()
    task=d['cells'].numpy()[x[:,:,1]]%5
    extra=opportunities(task,x[:,:,2],scores,scales(),WARM,CLOCK)
    tasks=summaries(x,task,scores,extra,WARM,HORIZON)
    hit_path=Path(f'driftHits{it}.json')
    z=json.loads(hit_path.read_text())
    assert z['it']==it and cfg['sha']==z['policy'] and z['source']==digest(source)
    assert sum(r['n'] for r in tasks.values())==z['episodes']
    for j,k in enumerate(TASKS):
        a,b=tasks[k]['first'],tasks[k]['later']
        assert a['events']==z['safety_on_first']['by_task'][j]
        assert a['events']+b['events']==z['base']['safety']['by_task'][j]
        for name in extra:
            assert b[name]==z['rules'][name]['within5']['safety']['by_task'][j]
    return dict(it=it,policy=cfg['sha'],classifier=z['classifier'],source=z['source'],
                hits=digest(hit_path),tasks=tasks)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))
