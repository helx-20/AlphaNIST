"""Compare classifiers using the original score's exact same-task budget on each step."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from advantage_check import sha_file
from drift_source import bindings
from five import TASKS
from safety_timing import combined
from score_capacity import accept, BREAKS
from score_split import scales
from state_risk import digest, load, predict
from timing_diagnostic import models, profile
from timing_stream import build_config, TICKS, LANES, WARM, HORIZON


def allocate(task, age, scores, cuts, first, divisor, alternatives=None):
    """All ranking inputs available before the action. No oracle chooses ticket counts."""
    assert scores.shape==(*task.shape,2) and task.shape==age.shape
    assert np.isfinite(scores).all() and ((scores>=0)&(scores<=1)).all()
    assert (age>=0).all() and 0<=first<len(task) and np.isin(task,np.arange(len(cuts))).all()
    assert divisor in (2,4)
    c,h = np.moveaxis(scores,-1,0)
    names = {'safety':c,'mixture':combined(c,h),'product':c*h}
    for key, value in (alternatives or {}).items():
        assert key not in names and value.shape==c.shape and np.isfinite(value).all()
        assert value.min()>=0 and value.max()<=1
        names[key] = value
    out = {k:np.zeros_like(age,dtype=np.int8) for k in names}
    budget = np.zeros((len(task),len(cuts)),dtype=np.int32)
    for t in range(first,len(task)):
        for k, cut in enumerate(cuts):
            live = task[t]==k
            src = np.flatnonzero(live&(age[t]>0))
            room = int((live&(age[t]==0)).sum())//divisor
            if not room or not len(src):
                continue
            _,x = accept(c[t,src],room,cut)
            n = int((x-1).sum())
            out['safety'][t,src] = x-1
            budget[t,k] = n
            if not n:
                continue
            for key in names:
                if key=='safety':
                    continue
                priorities = names[key][t,src,None]/BREAKS
                top = np.argsort(-priorities.ravel(),kind='stable')[:n]
                out[key][t,src] = np.bincount(top//len(BREAKS),minlength=len(src))
    for z in out.values():
        assert z.min()>=0 and z.max()<=7 and not z[age==0].any()
        for k in range(len(cuts)):
            assert np.array_equal((z*(task==k)).sum(1),budget[:,k])
    return out, budget


def link(tape, cells, starts, first, horizon):
    """Include all starts that could finish, even one-action failures."""
    root, slot, age, done, failed, unsafe = np.moveaxis(tape,-1,0)
    assert 0<=first<=len(age)-horizon and age.min()==0 and age.max()<horizon
    assert not age[0].any()
    assert ((unsafe>=0)&(unsafe<=failed)&(failed<=done)&(done<=1)).all()
    assert np.all((age+1==horizon)|(failed==unsafe))
    assert np.all((age+1<horizon)|(done==1))
    assert np.array_equal(age[1:],(age[:-1]+1)*(1-done[:-1]))
    assert np.array_equal(root[1:]!=root[:-1],done[:-1]==1)
    assert slot.min()>=0 and slot.max()<len(cells)
    issued = age==0
    opened = root[issued]
    assert np.array_equal(np.sort(opened),np.arange(len(opened)))
    assert starts==len(opened)+int(done[-1].sum())
    book = np.empty_like(opened)
    book[opened] = slot[issued]
    assert np.array_equal(book[root],slot)
    start = np.arange(len(age))[:,None]-age
    ok = (start>=first)&(start<=len(age)-horizon)
    tick, lane = np.nonzero(ok&(done==1))
    ids = root[tick,lane]
    assert len(ids)==len(np.unique(ids))==int((ok&issued).sum())
    lookup = np.full(len(opened),-1,dtype=np.int64)
    lookup[ids] = np.arange(len(ids))
    t,l = np.nonzero(ok)
    index = lookup[root[t,l]]
    assert index.min()>=0 and np.array_equal(lane[index],l)
    remaining = tick[index]-t+1
    length = age[tick,lane]+1
    assert (remaining>0).all() and np.array_equal(remaining+age[t,l],length[index])
    assert int(length.sum())==len(t)
    return dict(t=t,l=l,index=index,remaining=remaining,length=length,task=cells[slot[tick,lane]]%5,
                age=age[t,l],safety=unsafe[tick,lane]==1,timeout=failed[tick,lane]>unsafe[tick,lane])


def coverage(d, extra):
    task, ids, safety, left = d['task'],d['index'],d['safety'],d['remaining']
    def counts(k):
        return dict(total=int(k.sum()),by_task=np.bincount(task[k],minlength=5).tolist())
    def roll(mask):
        return np.bincount(ids[mask],minlength=len(task))>0
    groups = dict(ever=left>0, terminal=left==1, two_to_eight=(left>=2)&(left<=8),
                  within_eight=left<=8, nine_or_more=left>=9)
    results = dict(starts=counts(task>=0),safety=counts(safety),first_action=counts(safety&(d['length']==1)),
                   timeout=counts(d['timeout']),actions=len(ids))
    seen = {}
    report = {}
    for k, f in extra.items():
        paid = f[d['t'],d['l']]
        assert not (paid[d['age']==0]).any()
        chosen = paid>0
        hits = {name:roll(chosen&mask)&safety for name,mask in groups.items()}
        assert np.array_equal(hits['terminal']|hits['two_to_eight'],hits['within_eight'])
        assert np.array_equal(hits['within_eight']|hits['nine_or_more'],hits['ever'])
        seen[k] = hits
        copies = int(paid.sum())
        report[k] = dict(in_cohort=copies,outside_cohort=int(f.sum())-copies,
                         frames=int(chosen.sum()),starts=counts(roll(chosen)),
                         timeout_starts=counts(d['timeout']&roll(chosen)),
                         safety={name:counts(z) for name,z in hits.items()},
                         observed_remaining=int(np.dot(paid.astype(float),left)))
    results['rules'] = report
    paired = {}
    base = seen['safety']
    for k in seen:
        if k=='safety':
            continue
        paired[k] = {}
        for name,a in base.items():
            b = seen[k][name]
            paired[k][name] = dict(gained=counts(b&~a),lost=counts(a&~b),shared=counts(a&b))
    results['paired'] = paired
    return results

def check_features(path, stamp, nets, scores):
    """Independent CPU forward pass. Stored GPU scores define the rankings."""
    assert sha_file(path)==stamp
    obs = torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    assert obs.shape==(TICKS,LANES,294) and obs.dtype==torch.float32
    assert scores.shape==(TICKS,LANES,2)
    maximum = torch.zeros(2)
    large = torch.zeros(2,dtype=torch.long)
    for i in range(0,len(obs),8):
        x = obs[i:i+8].reshape(-1,294)
        pred = torch.stack([predict(net,x).softmax(1)[:,1] for net in nets],1)
        delta = (pred-scores[i:i+8].reshape(-1,2)).abs()
        maximum = torch.maximum(maximum,delta.max(0).values)
        large += (delta>.002).sum(0)
    assert torch.isfinite(maximum).all() and not large.any(),(maximum,large)
    return dict(maximum=maximum.tolist(),tolerance=.002,rows=TICKS*LANES)


def run(root, iteration):
    folder = root/'balanced20'/f'timing{iteration}'
    src = folder/'stream.pt'
    raw = load(src)
    nets,_,sha = models(root/'rollouts')
    cfg,_,panel,_,_ = bindings(root,iteration)
    assert raw['config']==build_config(cfg,sha)
    cells = raw['cells']
    assert torch.equal(cells,load(panel)['bank']['cells'].long()) and len(cells)==8192
    tape = raw['tape'].numpy()
    assert tape.shape==(TICKS,LANES,6) and len(bytes.fromhex(raw['signature']))==32
    d = link(tape,cells.numpy(),raw['starts'],WARM,HORIZON)
    scores = raw['scores']
    error = check_features(folder/'features.pt',raw['features'],nets,scores)
    p = scores.numpy()
    task = cells.numpy()[tape[:,:,1]]%5
    selected = profile(d['safety'][d['index']],d['remaining'],p[d['t'],d['l']],
                       d['task'][d['index']],d['age'])
    table = {}
    for divisor in (4,2):
        out, budget = allocate(task,tape[:,:,2],p,scales(),WARM,divisor)
        table[str(divisor)] = dict(total=int(budget.sum()),by_task=budget.sum(0).tolist(),
                                   covered=coverage(d,out))
    return dict(source=digest(src),features=raw['features'],initial=raw['signature'],
                settings=raw['config'],check=error,tasks=list(TASKS),profile=selected,comparison=table)


if __name__=='__main__':
    torch.set_num_threads(3)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))
