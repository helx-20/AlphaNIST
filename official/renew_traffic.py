"""Accounting for independent starts, completed versus censored forks, and occupied GPU steps."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import numpy as np
import torch


W=4096
TASKS=['大齿轮','16 毫米插销','12 毫米插销','8 毫米插杆','RJ45']
METHODS={'plain':'SearchGrowplain','duration':'RenewDuration','head':'RenewHead'}


def load(f):
    return torch.load(f,weights_only=True,map_location='cpu')


def digest(f):
    h=sha256()
    with f.open('rb') as src:
        for b in iter(lambda:src.read(8*1024**2),b''):
            h.update(b)
    return h.hexdigest()


def duration(events,ticks,t,lane,*,maximum=318):
    """A fresh draw at exactly t marks a destination, never the terminal of its copy."""
    assert maximum in (318,342)
    stride=ticks+2
    i=np.searchsorted(events,lane*stride+t,side='right')
    u=np.r_[events,(W+1)*stride][i]
    done=u//stride==lane
    d=np.where(done,u%stride,ticks)-t
    assert (d>=1).all() and (d<=maximum).all()
    return d,done


def distinct(ids):
    a,b=np.unique(ids,return_counts=True)
    assert not len(b) or b.max()<=2
    return a,b


def break_down(real,root,cx,cy,fx,fy,failures,pending):
    """A split start with a pending side stays pending even if its other side has failed."""
    complete=real&cx&cy
    partial=real&~(cx&cy)
    first=complete&fx&~fy
    second=complete&~fx&fy
    both=complete&fx&fy
    neither=complete&~(fx|fy)
    unknown=partial&(fx|fy)
    fork_failed=np.isin(failures,root[real])
    single=failures[~fork_failed]
    assert not np.isin(single,pending).any()
    assert np.array_equal(np.sort(root[real&(fx|fy)]),np.sort(failures[fork_failed]))
    assert not (unknown&fx&fy).any()
    out=dict(no_split_failed=len(single),parent_failed=int(first.sum()),child_failed=int(second.sum()),
             twice_failed=int(both.sum()),both_success=int(neither.sum()),
             split_open=int(partial.sum()),split_open_failed=int(unknown.sum()),
             no_split_open=len(pending),split_open_parent_failed=int((unknown&fx).sum()),
             split_open_child_failed=int((unknown&fy).sum()))
    assert sum(out[k] for k in ('no_split_failed','parent_failed','child_failed','twice_failed',
                'split_open_failed'))==len(failures)
    assert sum(out[k] for k in ('parent_failed','child_failed','twice_failed','both_success',
                'split_open'))==int(real.sum())
    return out


def unclosed(at,steps,excluded):
    """Find each lane's last reset with an outstanding first cycle that never forked."""
    assert np.unique(at).size==len(at)
    last=np.full(W,-1,np.int64)
    np.maximum.at(last,at%W,at)
    last=last[(last>=0)&(last<steps*W)]
    return last[~np.isin(last,excluded)]


def summarize(moves,pred,slots,at,failed,steps,expected,*,detail=False,minimum=32,margin=318):
    """Summarize one worker. All identities within the worker use root at original birth."""
    t,src,dst,_,root,slot,drop,age,*_=moves.T
    assert minimum in (8,32) and 350-minimum<=margin<=350
    assert (age>=minimum).all() and (age<=128).all() and (root==W*(t-age)+src).all()
    assert len(np.unique(root))==len(t)
    stride=steps+2
    events=np.sort(at%W*stride+at//W)
    dx,cx=duration(events,steps,t,src,maximum=350-minimum)
    dy,cy=duration(events,steps,t,dst,maximum=350-minimum)
    ids=np.asarray(failed[:,0],dtype=np.int64)
    froot=np.asarray(failed[:,1],dtype=np.int64)
    assert np.array_equal(failed[:,0],ids) and np.array_equal(failed[:,1],froot)
    fx=np.isin((t+dx-1)*W+src,ids)
    fy=np.isin((t+dy-1)*W+dst,ids)
    fu,n=distinct(froot)
    assert np.array_equal(fx|fy,np.isin(root,fu))
    assert np.array_equal(fx&fy,np.isin(root,fu[n==2]))
    assert ((~fx)|cx).all() and ((~fy)|cy).all()
    assert int((fx&fy).sum())==int((n==2).sum())
    full=t<=steps-margin
    assert (cx[full]&cy[full]).all()
    assert (dx+age<=350).all() and (dy+age<=350).all()
    assert len(pred)==len(moves)
    local=32-t%32
    acted=(at<steps*W)&~np.isin(at,t*W+dst)
    assert np.isin(t*W+dst,at).all()
    start=at[acted]
    assert np.isin(root,start).all() and np.isin(fu,start).all()
    assert set(np.unique(slots)).issubset(set(range(5)))
    assert np.isfinite(pred).all()
    if detail:
        pending=unclosed(at,steps,np.r_[root,t*W+dst])
        assert np.isin(pending,start).all()
        pending_slot=expected[np.isin(at,pending)]
        pending=at[np.isin(at,pending)]
        assert len(pending)+int((~cx).sum())+int((~cy).sum())==len(np.unique(at%W))-int((at>=steps*W).sum())
    out=[]
    for task in range(5):
        real=slots[slot]==task
        left=real&full
        y=dy[real]
        # Repeated failures of the same start are extra paths, never additional independent starts.
        seen=failed[slots[failed[:,2].astype(np.int64)]==task]
        a,q=distinct(seen[:,1])
        used=slots[expected[acted]]==task
        new=slots[drop]==task
        assert np.array_equal(np.sort(root[real&fx&fy]),a[q==2])
        out.append(dict(acted=int(used.sum()),raw=len(seen),roots=len(a),extra=int((q==2).sum()),
                        safety=int(seen[:,3].sum()),weighted=float(seen[:,4].sum()),
                        selected=int(real.sum()),replaced=int(new.sum()),steps=int(y.sum()),
                        original_steps=int(dx[real].sum()),cross_steps=int(np.maximum(y-local[real],0).sum()),
                        censored=int((real&~cy).sum()),past=int((real&(dy>local)).sum()),
                        completed_source=int((real&cx).sum()),completed_copy=int((real&cy).sum()),
                        early=int(left.sum()),time_source=int(dx[left].sum()),time_copy=int(dy[left].sum()),
                        predicted=float(pred[left,2].sum()),both_failed=int((left&fx&fy).sum()),
                        source_only=int((left&fx&~fy).sum()),copy_only=int((left&fy&~fx).sum()),
                        neither=int((left&~fx&~fy).sum())))
        if detail:
            q=break_down(real,root,cx,cy,fx,fy,a,pending[slots[pending_slot]==task])
            assert q['twice_failed']==out[-1]['extra']
            q['no_split_success']=int(used.sum())-int(real.sum())-q['no_split_failed']-q['no_split_open']
            assert q['no_split_success']>=0
            out[-1].update(q)
        assert out[-1]['raw']==out[-1]['roots']+out[-1]['extra']
        assert sum(out[-1][k] for k in ('both_failed','source_only','copy_only','neither'))==out[-1]['early']
    return out


def combine(items):
    return {k:sum(v[k] for v in items) for k in items[0]}


def check_origins(anchors,first):
    assert first in (74,76)
    base=anchors['plain']
    if first==74:
        assert all(v==base for v in anchors.values())
        return
    assert set(anchors) in ({'price','plain'},{'price','plain','sprint'})
    assert len({a[1] for a in anchors.values()})==len(anchors)
    for a in anchors.values():
        assert len(a[0])==len(a[2])==2 and all(len(x)==3 for x in a[2])
        assert [x[0] for x in a[2]]==[x[0] for x in base[2]]


def run(root,n,*,detail=False,methods=METHODS,first=74,sprint_age=32):
    assert sprint_age in (8,32) and (sprint_age==32 or methods.get("sprint")=="RenewSprint")
    assert first in (74,76)
    begin=72000 if first==74 else 76000
    assert n in (36,4000)
    out={}
    for method,stem in methods.items():
        name=stem+f'S{first}U'+str(n)
        report=Path(name+'.json')
        record=json.loads(report.read_bytes())
        assert record['updates']==record['entropy_on']==n and record['entropy_off']==0
        assert record['stem']==name and record['age']==begin+n and record['solver_faults']==0
        arm=record['arm']
        assert (arm=='control')==(method=='plain')
        folder=root/'target20'/'search'/name
        ranks=[]
        assert [row['seed'] for row in record['ranks']]==[first,first+1]
        for i,seed in enumerate([first,first+1]):
            r=record['ranks'][i]
            for k,f in [('record',f'{arm}-{seed}'),('tape',f'pool-{seed}'),('coverage',f'coverage-{arm}-{seed}')]:
                assert digest(folder/(f+'.pt'))==r[k]
            b=load(folder/f'{arm}-{seed}.pt')
            tape=load(folder/f'pool-{seed}.pt')
            c=load(folder/f'coverage-{arm}-{seed}.pt')
            slot_task=b['slots']['cells'].numpy()%5
            u,s=b['draw_summary']['resets'].numpy().astype(np.int64).T
            y=c['rows'].numpy()
            data=summarize(tape['moves'].numpy().astype(np.int64) if arm=='tree' else np.empty((0,11),np.int64),
                           tape['selected'].numpy() if arm=='tree' else np.empty((0,4)),slot_task,u,y,n*32,s,detail=detail,
                           minimum=sprint_age if method=='sprint' else 32,margin=350-sprint_age)
            z=combine(data)
            if arm=='tree':
                b1=r['branches']
                assert [v['selected'] for v in data]==b1['by_task']
                assert z['acted']==b1['acted'] and z['selected']==z['replaced']==b1['skipped']
                assert z['steps']==b1['second']['steps'] and z['censored']==b1['second']['censored']
                assert z['cross_steps']==b1['second']['steps_past_block']
                assert z['original_steps']==b1['original']['steps']
            else:
                assert z['acted']==int((u<n*32*W).sum()) and z['extra']==0
            assert z['roots']==r['unique_failed_starts'] and z['raw']==r['raw_failures']
            assert z['safety']==r['safety']
            for j,raw in enumerate(data):
                assert raw['raw']==r['by_task'][j][2] and raw['safety']==r['by_task'][j][3]
                assert abs(raw['weighted']-r['weighted_by_task'][j][2])<1.e-6
                raw['total_steps']=r['by_task'][j][0]
            ranks.append(data)
            del b,c,tape
        rows=[combine(list(two)) for two in zip(*ranks,strict=True)]
        total=combine(rows)
        assert total['total_steps']==n*32*W*2 and total['raw']==record['total']['failed']
        out[method]=dict(receipt=digest(report),initial=record['initial'],start=record['start'],first=record['first'],
                         by_task=rows,total=total)
    check_origins({k:(v['initial'],v['start'],v['first']) for k,v in out.items()},first)
    return dict(updates=n,tasks=TASKS,complete_margin=350-sprint_age,groups=out)


if __name__=='__main__':
    torch.set_num_threads(2)
    assert len(sys.argv)==3 or (len(sys.argv)==4 and sys.argv[3]=='detail')
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2]),detail=len(sys.argv)==4),allow_nan=False,indent=2))
