"""Extend the audited 53k training costs along the actual official continuation."""
import json
import sys
from pathlib import Path

import torch
from training_budget import run as prior,windows,sha
from training_history import trials,read,HERE
from fixed_five import TASKS,SEEDS,verify
from five_banks import OFFICIAL


def cost(root):
    old,stamp=read(HERE/'budget53000.json')
    assert prior()==old and tuple(old['tasks'])==TASKS
    summary,h=read(HERE/'officialFive.json')
    verify(summary)
    train=summary['training']['official']['adaptive']
    log=Path('balancedStableA.log')
    assert sha(log)==train['log']
    lines=log.read_text().splitlines()
    assert train['start']==old['segments'][-1]['model'] and train['solver_faults']==0
    assert train['model']['sha']==OFFICIAL and train['seeds']==[66,67] and train['entropy']==.006
    steps,left=windows(lines,32000,8192)
    assert steps.tolist()==[r[0] for r in train['task_counts']] and left==0
    assert int(steps.sum())==train['total']['steps']==262144000
    total=old['steps']+int(steps.sum())
    assert total==train['model']['observations']==8650883072
    bounds=[[v+int(step) for v in old['per_task_bounds'][t]] for t,step in zip(TASKS,steps,strict=True)]
    assert sum(x for x,y in bounds)==total-old['unassigned']
    assert all(y-x==old['unassigned'] for x,y in bounds)
    rows=[]
    for i,seed in enumerate(SEEDS):
        p=(root/'fiveBanks'/str(seed)/'official.json' if i else root/'validation8741'/'balancedStableA-54000.json')
        x=trials(p,seed,54)
        row=summary['records'][i]['models']['official']
        assert x['model']==row['sha']==OFFICIAL and x['record']==row['record']
        assert x['by_task']==row['by_task']
        rows.append(x)
    tested=summary['totals']['official']
    assert tested['by_task']==[sum(v) for v in zip(*(x['by_task'] for x in rows))]
    assert all(sum(v)==20480 for v in zip(*(tested[k] for k in ('by_task','safety','timeout'))))
    return dict(tasks=list(TASKS),steps=total,old=stamp,additional=steps.tolist(),release=h,
                per_task_bounds=bounds,unassigned=old['unassigned'],model=OFFICIAL,results=tested)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(cost(Path(sys.argv[1])),indent=2))
