"""What could an ideal choice among the four recorded inference scales have fixed?"""
from pathlib import Path
from itertools import combinations
import sys,json
import torch
import numpy as np

from apex_grid_panel import KEYS,SEEDS,RATES,ENDS,SHORT,GROUPS,TASKS,choose,build,changes,check_slots
from apex_grid import digest,HERE
from global_suite import lanes
from five_development import audit
from force_panel import detail
from apex_panel import classify

PANEL='apexGridCheck97.json'
HASH='9d30691bc94539c702a4b072ad27c66454b127f3fdc4bfc0505e2e523af04a95'


def best(x):
    return 3-x[...,::-1].argmax(-1)


def bounds(y,slots):
    """All counts are failures. Selection with held-out banks never uses their outcomes."""
    assert y.shape==(*slots.shape,4) and y.dtype.kind in 'iu' and slots.shape[:2]==(5,5)
    assert np.isin(y,np.arange(6)).all()
    ok=(y==0).astype(np.int64)
    n=y.shape[-2]
    hits=ok.sum(2)
    whole=choose(hits.sum(1))
    tasks=[choose(hits[:,t]) for t in range(5)]
    folds=np.stack([a['indices'] for a in tasks],1)
    assert folds.shape==(5,5) and (folds==best(hits.sum(0)-hits)).all()
    total=hits.sum((0,1))
    common=int(best(total))
    same=np.broadcast_to(np.array(whole['indices'])[:,None],(5,5))
    def evaluate(ix):
        return np.take_along_axis(y,np.broadcast_to(ix[:,:,None,None],(*slots.shape,1)),axis=-1)[...,0]
    z=evaluate(folds)
    g=evaluate(same)
    assert (z==0).sum()==sum(a['success'] for a in tasks)
    assert (g==0).sum()==whole['success']
    def transfer(before,after):
        return np.bincount((2*(before>0)+(after>0)).ravel(),minlength=4).reshape(2,2).tolist()
    group=GROUPS[y]
    all_bad=~(y==0).any(-1)
    pattern=((y>0)*np.array([1,2,4,8])).sum(-1)
    assert np.array_equal(all_bad,pattern==15)
    by_task=[]
    for t,k in enumerate(TASKS):
        before=y[:,t,:,common]
        same_kind=all_bad[:,t]&np.all(group[:,t]==group[:,t,:,0,None],axis=-1)
        forced=(group[:,t]==1).all(-1)
        step_forced=forced&np.all(y[:,t]==y[:,t,:,0,None],axis=-1)
        at=np.bincount(group[:,t,:,0][same_kind],minlength=4)
        assert not at[0] and at[1]==forced.sum()
        mixed=int(all_bad[:,t].sum()-at.sum())
        hist=np.bincount(pattern[:,t].ravel(),minlength=16)
        same_slot=0
        num_slots=0
        oracle=[]
        for b in range(5):
            _,ix=np.unique(slots[b,t],return_inverse=True)
            score=np.column_stack([np.bincount(ix,weights=x) for x in ok[b,t].T]).astype(int)
            oracle.append(int(n-score.max(1).sum()))
            num_slots+=len(score)
            same_slot+=int(np.unique(slots[b,t,all_bad[b,t]]).size)
        failure=n*5-hits[:,t].sum(0)
        oracles=[int(failure[common]),int(failure.min()),sum(oracle),int(hist[-1])]
        assert min(oracles)>=0 and np.all(np.diff(oracles)<=0)
        by_task.append(dict(name=k,failure=failure.tolist(),fixed_task=float(RATES[int(best(-failure))]),
                 held=[RATES[i] for i in folds[:,t]],held_failure=int((z[:,t]>0).sum()),
                 held_common_failure=int((g[:,t]>0).sum()),oracles=oracles,slots=num_slots,persistent_slots=same_slot,
                 failures_by_mask=hist.tolist(),mix=mixed,constant=at.tolist(),same_force_stage=int(step_forced.sum()),
                 held_vs_common=transfer(g[:,t],z[:,t]),held_vs_best=transfer(before,z[:,t]),
                 reference_classes=np.bincount(y[:,t,:,common][all_bad[:,t]],minlength=6).tolist()))
    def total_of(key):
        return np.asarray([r[key] for r in by_task]).sum(0).tolist()
    out={k:total_of(k) for k in by_task[0] if k not in ('name','fixed_task','held')}
    assert sum(out['failures_by_mask'])==y.size//4 and out['mix']+sum(out['constant'])==out['oracles'][-1]
    assert out['held_failure']-out['held_common_failure']==out['held_vs_common'][0][1]-out['held_vs_common'][1][0]
    assert out['held_failure']-out['oracles'][0]==out['held_vs_best'][0][1]-out['held_vs_best'][1][0]
    return dict(rates=RATES,classes=ENDS,coarse=SHORT,n=int(y.size//4),global_best=RATES[common],held=whole,
                order=('global','task','bank_task_slot','trial'),tasks=by_task,totals=out)


def inspect(root,details=False):
    assert digest(HERE/PANEL)==HASH
    public=json.loads((HERE/PANEL).read_bytes())
    raw,past,paths,files=build(root)
    assert files==public['files']
    terminal=[]
    slot=[]
    clock=[]
    for s,r in zip(SEEDS,public['records'],strict=True):
        assert r['seed']==s
        folder=root/'fiveBanks'/str(s)
        stems=r['files']
        rec,ok,index=audit(folder,s,{k:(stems[k],paths[k][0]) for k in KEYS})
        assert all(r[k]==v for k,v in rec.items())
        d=[]
        times=[]
        for k in KEYS:
            path=folder/(stems[k]+'.json')
            row=r['models'][k]
            coarse=lanes(path,row,ok[k])
            y=classify(detail(path,row,coarse)[0],coarse[1])
            assert np.array_equal(y==0,ok[k])
            d.append(y)
            times.append(coarse[1])
        clock.append(np.stack(times,-1))
        slot.append(index)
        terminal.append(np.stack(d,-1))
    slots=np.stack(slot)
    check_slots(slots)
    y=np.stack(terminal)
    q=public['diagnostic']
    for i,j in combinations(range(4),2):
        key=str(int(100*RATES[i]))+'_'+str(int(100*RATES[j]))
        assert changes(GROUPS[y[...,i]],GROUPS[y[...,j]])==q['transfers'][key]
    z=bounds(y,slots)
    assert z['held']==q['held'] and z['totals']['slots']==public['slots']
    assert z['n']==public['trials']
    for k,n in zip(KEYS,z['totals']['failure'],strict=True):
        assert public['totals'][k]['success']==z['n']-n
    z['source']=HASH
    if details:
        return z,y,slots,np.stack(clock)
    return z


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(inspect(Path(sys.argv[1])),allow_nan=False,indent=2))
