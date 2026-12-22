"""Shadow a periodic split on natural trajectories with one vote per lane."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from continuation_pairs import rankings
from drift_plan import CLOCK, HORIZON, LANES, ROUNDS, WARM
from five import TASKS
from light_split import plan
from state_risk import digest, load
from timing_calibration import fixed_input, LOCK
from timing_report import link

DRAW_SEED = 820066


def match(a,b):
    """Same random choice per set of four. The row index is the global draw number."""
    assert a.shape == b.shape and a.ndim == 2 and a.shape[1] == 4
    for z in (a,b):
        assert len(np.unique(z)) == z.size
    _,i,j = np.intersect1d(a.ravel(),b.ravel(),assume_unique=True,return_indices=True)
    same = (i//4)==(j//4)
    aligned = int((i==j).sum())
    independent = int((~same).sum())
    return dict(common=len(i),aligned=aligned,offset=len(i)-aligned-independent,
                independent=independent,expected=aligned/4+independent/16)


def groups(p):
    """Reconstruct exact pre-draw positions from the rotated survivor lists."""
    col = torch.arange(4)[None,:]
    g = torch.cat((p.dst[:,None],p.keep),1)
    a = g.gather(1,(col-p.drop[:,None])%4)
    assert torch.equal(a[torch.arange(len(a)),p.drop],p.dst)
    return a.numpy()

NAMES = ('safety','adjusted_mixture','adjusted_product')


def replay(task, age, scores, quota):
    """Re-use the same inspection clocks, row order and random offsets."""
    assert task.ndim==2 and task.shape==age.shape
    assert np.isin(task,np.arange(5)).all() and (age>=0).all()
    assert all(scores[k].shape==task.shape for k in NAMES)
    weight = torch.ones(task.shape[1])
    generators = {k:torch.Generator().manual_seed(DRAW_SEED) for k in NAMES}
    out = {k:np.zeros_like(task,dtype=np.int8) for k in NAMES}
    records = {}
    for tick in range(len(task)):
        team = torch.as_tensor(task[tick],dtype=torch.long)
        clock = torch.as_tensor(age[tick],dtype=torch.long)
        plans = {k:plan(team,clock,weight,torch.as_tensor(scores[k][tick],dtype=torch.float64),
                        generators[k],quota=quota) for k in NAMES}
        raw = plans['safety']
        quartet = {k:groups(p) for k,p in plans.items()}
        row = team[raw.dst].numpy()
        for k,p in plans.items():
            assert torch.equal(p.drop,raw.drop) and torch.equal(p.fan,raw.fan)
            assert torch.equal(team[p.src[p.owner]],team[raw.dst])
            assert np.array_equal(team.numpy()[quartet[k]],np.repeat(row[:,None],4,axis=1))
            assert not np.isin(p.src.numpy(),quartet[k]).any()
            assert len(p.src.unique())==len(p.src)
            out[k][tick,p.src.numpy()] = (p.fan-1).numpy()
            assert int(out[k][tick].sum())==len(row)
            assert not out[k][tick,age[tick]==0].any()
        for i,first in enumerate(NAMES):
            for second in NAMES[i+1:]:
                key = first+'_vs_'+second
                bundle = records.setdefault(key,[{} for _ in range(5)])
                for t in range(5):
                    mask = task[tick]==t
                    a,b = [out[k][tick,mask] for k in (first,second)]
                    assert int(a.sum())==int(b.sum())==int((row==t).sum())
                    assert np.count_nonzero(a)==np.count_nonzero(b)
                    pair = [quartet[k][row==t] for k in (first,second)]
                    same = match(*pair)
                    dst = [plans[k].dst.numpy()[row==t] for k in (first,second)]
                    entry = dict(sources=int((a>0).sum()),copies=int(a.sum()),
                                 shared_sources=int(((a>0)&(b>0)).sum()),
                                 shared_copies=int(np.minimum(a,b).sum()),
                                 observed=len(np.intersect1d(*dst)),**same)
                    for name,value in entry.items():
                        bundle[t][name] = bundle[t].get(name,0)+value
    for key,rows in records.items():
        total = {v:sum(x[v] for x in rows) for v in rows[0]}
        for x in rows+[total]:
            assert x['aligned']+x['offset']+x['independent']==x['common']<=4*x['copies']
            assert x['expected']<=x['copies'] and x['observed']<=x['copies']
            assert x['shared_sources']<=x['sources'] and x['shared_copies']<=x['copies']
        records[key] = dict(total=total,by_task=rows)
    return out,records


def run(root, iteration, report):
    from timing_report import coverage
    lock = fixed_input(Path(__file__).with_name('timingCalibration53.json'))
    f = root/'balanced20'/f'timing{iteration}'/'stream.pt'
    source = digest(f)
    audit = json.loads(report.read_bytes())
    assert audit['source']==source and max(audit['check']['maximum'])<=.002
    raw = load(f)
    assert raw['config']==audit['settings'] and raw['config']['iteration']==iteration
    tape = raw['tape'].numpy()
    cells = raw['cells'].numpy()
    d = link(tape,cells,raw['starts'],WARM,HORIZON)
    ticks = WARM+np.arange(ROUNDS)*CLOCK
    assert ticks[-1]+HORIZON==len(tape) and tape.shape[1]==LANES
    task,age = cells[tape[ticks,:,1]]%5,tape[ticks,:,2]
    data = raw['scores'].numpy()[ticks]
    assert data.shape==(ROUNDS,LANES,2)
    scores = {k:v.reshape(task.shape) for k,v in
              rankings(data.reshape(-1,2),lock['curves']).items() if k in NAMES}
    results = {}
    for quota in (100,50):
        extra, overlap = replay(task,age,scores,quota)
        paid = {k:np.zeros(tape.shape[:2],dtype=np.int8) for k in NAMES}
        for k,x in extra.items():
            paid[k][ticks] = x
        covered = coverage(d,paid)
        assert covered['starts']==audit['comparison']['2']['covered']['starts']
        results[quota] = dict(covered=covered,overlap=overlap)
    return dict(iteration=iteration,source=source,calibration=LOCK,tasks=list(TASKS),
                first=WARM,period=CLOCK,checks=ROUNDS,draw_seed=DRAW_SEED,comparison=results)


if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3])),
                     indent=2,allow_nan=False))
