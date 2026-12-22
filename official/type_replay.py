"""Replay source restrictions and low-score lotteries at fixed split thresholds."""
import json
from pathlib import Path
import sys

import numpy as np

from drift_plan import CLOCK,ROUNDS,WARM,HORIZON,TICKS,LANES
from pool_replay import assignment,SEED,LABELS
from start_groups import TAGS,TASKS
from state_risk import digest,load
from timing_report import link

NEAR=TAGS.index('start_near_assembled')


def proposal(cell,age,rid,c,coins,near,match,retire=True,*,fixed=None,trace=None,relax=False):
    """No outcomes as inputs. Preserve task-wide ranks and do not backfill the high end."""
    assert cell.shape==age.shape==rid.shape==c.shape and cell.ndim==2
    assert cell.dtype.kind in 'iu' and 0<=cell.min()<=cell.max()<35
    assert age.min()>=0 and rid.min()>=0 and np.isfinite(c).all()
    assert coins.shape==(len(cell),5,cell.shape[1]//4) and np.isin(coins,np.arange(4)).all()
    assert (c>=0).all() and (c<=1).all()
    mass=np.full(int(rid.max())+1,4,dtype=np.int8)
    fan=np.zeros_like(age)
    wanted=np.zeros_like(age)
    pool=np.zeros_like(age,bool)
    lost=pool.copy()
    tag=cell//5
    if fixed is not None:
        assert not retire
        assert fixed.shape==rid.shape and np.isin(fixed,[0,1,2,4]).all()
    if trace is not None:
        trace.update(mass=np.empty_like(rid),capacity=[])
    assert not relax or match
    for i,roots in enumerate(rid):
        assert len(np.unique(roots))==len(roots)
        units=mass[roots] if fixed is None else fixed[i]
        if trace is not None:
            trace['mass'][i]=units
        for t in range(5):
            eligible=np.flatnonzero((cell[i]%5==t)&(age[i]>0)&(units>=2))
            n=len(eligible)
            order=eligible[np.argsort(-c[i,eligible],kind='stable')]
            src=order[:n//50]
            low=order[n//50:][::-1]
            low=low[units[low]==4]
            wish=np.where((np.arange(len(src))<n//200)&(units[src]==4),4,2)
            if near:
                keep=tag[i,src]==NEAR
                src,wish=src[keep],wish[keep]
            wanted[i,src]=wish
            offset=0
            for label in (range(7) if match else (None,)):
                if label is None:
                    source,options,dest=src,wish,low
                else:
                    same=tag[i,src]==label
                    source,options=src[same],wish[same]
                    dest=low[tag[i,low]==label]
                cap=len(dest)//4
                if trace is not None:
                    trace['capacity'].append((i,t,-1 if label is None else label,
                                               len(dest),int((options-1).sum()),len(source)))
                source=source[:cap]
                desired=options[:cap]==4
                grant=np.where(desired&(desired.cumsum()<=(cap-len(source))//2),4,2)
                count=int((grant-1).sum())
                group=(low[offset*4:(offset+count)*4] if relax else dest[:4*count]).reshape(-1,4)
                drop=group[np.arange(count),coins[i,t,offset:offset+count]]
                offset+=count
                fan[i,source]=grant
                pool[i,group]=True
                lost[i,drop]=True
                if retire:
                    mass[roots[group]]=0
                    mass[roots[source]]//=grant.astype(np.int8)
    assert (fan<=wanted).all() and not (lost&~pool).any()
    assert not (pool&(wanted>0)).any() and not ((pool|(wanted>0))&(age==0)).any()
    if retire:
        assert len(np.unique(rid[pool]))==pool.sum()
    if near:
        assert not (fan[tag!=NEAR]>0).any()
    extra=np.maximum(fan.astype(int)-1,0)
    assert 4*lost.sum()==pool.sum() and extra.sum()==lost.sum()
    match=match and not relax
    for i in range(35 if match else 5):
        region=(cell if match else cell%5)==i
        assert extra[region].sum()==lost[region].sum() and pool[region].sum()==4*lost[region].sum()
    return wanted,fan,pool,lost


def describe(offer,fan,pool,lost,rid,label,lead,age,region):
    """Count each selected original once for coverage. Copies are requests, not realized paths."""
    selected=(fan>0)&region
    extra=np.maximum(0,fan.astype(int)-1)
    requested=np.maximum(0,offer.astype(int)-1)
    unique=lambda a:len(np.unique(rid[a]))
    def causes(mask):
        ids,indices=np.unique(rid[mask],return_index=True)
        return np.bincount(label[mask][indices],minlength=3).tolist()
    def number(want,got):
        return int(((offer==want)&(fan==got)&region).sum())
    ids,idx,freq=np.unique(rid[region&pool],return_index=True,return_counts=True)
    expected_origins=np.bincount(label[region&pool][idx],weights=1-.75**freq,minlength=3)
    return dict(requested=int(requested[region].sum()),copies=int(extra[region].sum()),
                expected_origins=expected_origins.tolist(),
                four_to_two=number(4,2),four_to_zero=number(4,0),two_to_zero=number(2,0),
                events=int(selected.sum()),four=int((fan[region]==4).sum()),
                split_before_six=unique(selected&(age<=5)),
                at_risk=causes(region&(age>0)),selected=causes(selected),
                within_eight=causes(selected&(lead<=8)),lost=causes(region&lost),
                expected_draws=(np.bincount(label[region&pool],minlength=3)*.25).tolist())


def overlaps(a,b,rid,region):
    """Same source point and same originating episode are different events."""
    mask=(a>0)&region
    second=(b>0)&region
    common=mask&second
    return dict(first=int(mask.sum()),second=int(second.sum()),same_point=int(common.sum()),
                same_fan=int((common&(a==b)).sum()),
                origins_first=len(np.unique(rid[mask])),origins_second=len(np.unique(rid[second])),
                common_origins=len(np.intersect1d(rid[mask],rid[second])))


def capacities(trace,offer,fan,cell):
    """Aggregate each task-time cell only after applying the local quota."""
    rows=np.array(trace['capacity'],dtype=int)
    time,task,tag,low,want,events=rows.T
    assert rows.shape==(len(cell)*35,6)
    keys=(time*5+task)*7+tag
    assert np.array_equal(keys,np.arange(len(rows)))
    which=np.arange(len(cell))[:,None]*35+(cell%5)*7+cell//5
    def by_cell(values):
        sums=np.bincount(which.ravel(),weights=values.ravel(),minlength=len(rows))
        return sums.astype(int)
    assert np.array_equal(want,by_cell(np.maximum(offer.astype(int)-1,0)))
    assert np.array_equal(events,by_cell(offer>0))
    got=by_cell(np.maximum(fan.astype(int)-1,0))
    four=by_cell(offer==4)
    cap=low//4
    served=np.minimum(events,cap)
    expected=served+2*np.minimum(four,(cap-served)//2)
    # A request for four descendants needs two additional places after
    # covering every retained source once. Leftover single places can be idle.
    assert np.array_equal(got,expected)
    assert np.array_equal(served,by_cell(fan>0))
    def stats(mask):
        active=mask&(want>0)
        return dict(cells=int(mask.sum()),active=int(active.sum()),
                    no_place=int((active&(cap==0)).sum()),
                    insufficient=int((want[mask]>cap[mask]).sum()),
                    supply_active=int(cap[active].sum()),requested=int(want[mask].sum()),
                    usable=int(np.minimum(want[mask],cap[mask]).sum()),
                    copies=int(got[mask].sum()),unpaired=int((np.minimum(want,cap)-got)[mask].sum()))
    return dict(by_tag=[stats(tag==j) for j in range(7)],
                near_by_task=[stats((tag==NEAR)&(task==j)) for j in range(5)],
                near_columns=['round','task','low','capacity','requested','copies'],
                near_slots=np.stack([time,task,low,cap,want,got],axis=1)[tag==NEAR].tolist())


def run(root,it):
    ref=json.loads(Path(__file__).with_name(f'timingFlow{it}.json').read_text())
    file=root/'balanced20'/f'timing{it}'/'stream.pt'
    assert digest(file)==ref['source']
    raw=load(file)
    assert raw['config']==ref['settings'] and raw['signature']==ref['initial']
    assert ref['tasks']==list(TASKS)
    tape=raw['tape'].numpy()
    cells=raw['cells'].numpy()
    link(tape,cells,raw['starts'],WARM,HORIZON)
    ticks=WARM+np.arange(ROUNDS)*CLOCK
    rid,slot,age,done,failed,safety=np.moveaxis(tape,-1,0)
    roots=rid[ticks]
    cell=cells[slot[ticks]]
    ages=age[ticks]
    score=raw['scores'].numpy()[ticks,:,0]
    coins=np.random.default_rng(SEED).integers(0,4,(len(ticks),5,LANES//4))
    start=ticks[:,None]-ages
    cohort=(start>=WARM)&(start<=TICKS-HORIZON)
    at,lane=np.where(done)
    idx=rid[at,lane]
    assert len(idx)==len(np.unique(idx))
    labels=np.full(raw['starts'],-1)
    finish=np.full(raw['starts'],-1)
    labels[idx]=2*failed[at,lane]-safety[at,lane]
    finish[idx]=at+1
    label=labels[roots]
    lead=finish[roots]-ticks[:,None]
    assert 0<=label.min()<=label.max()<=2 and 1<=lead.min()<=lead.max()<=HORIZON
    origin=np.full(raw['starts'],-1)
    origin[roots]=cell
    assert np.array_equal(origin[roots],cell)
    out=dict(source=ref['source'],tasks=TASKS,tags=TAGS,classes=LABELS,
             seed=SEED,schedule=[int(ticks[0]),int(ticks[-1]),CLOCK])
    for word,retire in [('unit',False),('retire',True)]:
        results={}
        traces,arms={},{}
        for k,near,match in [('broad',False,False),('near',True,False),
                             ('matched',False,True),('both',True,True)]:
            args=proposal(cell,ages,roots,score,coins,near,match,retire,trace=traces.setdefault(k,{}))
            arms[k]=args
            offer,fan,pool,lost=args
            if k=='broad':
                expected=assignment(cell%5,ages,roots,score,np.zeros_like(score),coins,False,retire)
                for x,y in zip(args[1:],expected,strict=True):
                    np.testing.assert_array_equal(x,y)
                base=offer
            elif not retire:
                assert np.array_equal(offer,np.where(cell//5==NEAR,base,0) if near else base)
            def stat(mask):
                return describe(*args,roots,label,lead,ages,mask)
            results[k]=dict(all=stat(ages>=0),cohort=stat(cohort),
                            by_tag=[stat(cell//5==i) for i in range(7)],
                            by_task=[stat(cell%5==i) for i in range(5)])
            for name in ('by_tag','by_task'):
                for field,value in results[k]['all'].items():
                    rows=[row[field] for row in results[k][name]]
                    np.testing.assert_allclose(np.sum(rows,0),value,atol=1e-10,rtol=0)
        out[word]=results
        if not retire:
            continue
        other=proposal(cell,ages,roots,score,coins,False,True,False,
                       fixed=traces['broad']['mass'],trace=traces.setdefault('same_candidates',{}))
        np.testing.assert_array_equal(other[0],arms['broad'][0])
        relaxed=proposal(cell,ages,roots,score,coins,False,True,False,
                         fixed=traces['matched']['mass'],relax=True)
        for x,y in zip(relaxed[:2],arms['matched'][:2],strict=True):
            np.testing.assert_array_equal(x,y)
        arms.update(same_candidates=other,same_sources=relaxed)
        out['capacity']={k:capacities(traces[k],*arms[k][:2],cell)
                         for k in ('matched','same_candidates')}
        out['fixed']={}
        for k in ('same_candidates','same_sources'):
            out['fixed'][k]=dict(all=describe(*arms[k],roots,label,lead,ages,ages>=0),
                                 by_tag=[describe(*arms[k],roots,label,lead,ages,cell//5==i)
                                         for i in range(7)])
        out['overlap']={k:overlaps(arms['broad'][1],arms[k][1],roots,cell//5==NEAR)
                        for k in ('matched','near','same_candidates')}
    return out


if __name__=='__main__':
    print(json.dumps({str(i):run(Path(sys.argv[1]),i) for i in (53000,54000)},indent=2))
