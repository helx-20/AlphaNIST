"""Reconstruct task costs on the training path ending at model 53,000."""
from ast import literal_eval
import json
from pathlib import Path

import numpy as np
import torch

from five import TASKS
from matched import sha


LOGS=('fiveB4096-0','fiveC4096-0','fiveD4096-0','fiveE4096-0','officialF','officialG',
      'weightedH','weightedI','weightedJ','controlK','controlL','weightedM','weightedN',
      'weightedO','weightedP')
ENDS=(24999,29999,34999,36400,39999,42000,45000,*range(46000,53001,1000))


def windows(lines,ticks,lanes):
    """Bound costs for an unfinished window without inventing its task mix."""
    a={}
    audit={}
    for x in lines:
        if x.startswith(('FIVE_WINDOW ','AUDIT ')):
            prefix,t,payload=x.split(' ',2)
            t=int(t)
            if t>ticks:
                continue
            if prefix=='AUDIT':
                assert t not in audit
                audit[t]=literal_eval(payload.split(' lr ')[0])
            else:
                assert t not in a
                a[t]=literal_eval(payload)
    assert list(a)==list(range(3200,ticks+1,3200)) and audit[ticks][0]==0
    known=np.zeros(5,dtype=np.int64)
    total=0
    for t,m in a.items():
        table=np.asarray(m)
        assert table.shape==(5,5)
        counts=table[:,:2].astype(np.int64)
        assert (counts==table[:,:2]).all() and (counts>=0).all()
        assert counts[:,0].sum()==3200*lanes
        known+=counts[:,0]
        total+=int(counts[:,1].sum())
        assert audit[t][0]==0 and audit[t][1]==total
    remaining=ticks%3200*lanes
    assert known.sum()+remaining==ticks*lanes
    return known,remaining


def run():
    records=[]
    prior=-1
    path=None
    assigned=np.zeros(5,dtype=np.int64)
    budget=missing=0
    for name,it in zip(LOGS,ENDS,strict=True):
        lines=Path(name+'.log').read_text().splitlines()
        workers=1 if it<=42000 else 2
        lanes=workers*4096
        parents=[Path(x.split()[1]) for x in lines if x.startswith('CONTINUE ')]
        assert parents==([path]*workers if path else [])
        assert sum(x.startswith(f'FIVE_BANK {TASKS}') for x in lines)==workers
        assert sum(x.startswith('FIVE_OFFICIAL ') for x in lines)==workers*(it>36400)
        assert sum(x.startswith('TASK_SHARE [0.15, 0.15, 0.15, 0.15, 0.4]') for x in lines)==workers*(it>42000)
        info,=[x.split() for x in lines if x.startswith('VERIFIED ') and
               x.split()[1].endswith(f'/model_{it}.pt')]
        path=Path(info[1])
        ticks=int(info[2])
        assert int(info[3])>=ticks==32*(it-prior)
        known,left=windows(lines,ticks,lanes)
        assigned+=known
        missing+=left
        budget+=ticks*lanes
        m=torch.load(path,map_location='cpu',weights_only=False)
        assert m['iter']==it
        for module in ('actor','critic'):
            assert int(m[module+'_state_dict']['obs_normalizer.count'])==budget
        records.append(dict(first=prior+1,last=it,model=sha(path),lanes=lanes,steps=ticks*lanes,
                            cumulative=budget,assigned=known.tolist(),unassigned=left))
        prior=it
    assert path==Path(Path('stable.path').read_text().strip())
    assert assigned.sum()+missing==budget==42001*131072+11000*262144
    limits={k:[int(x),int(x+missing)] for k,x in zip(TASKS,assigned,strict=True)}
    return dict(tasks=list(TASKS),steps=budget,unassigned=missing,per_task_bounds=limits,
                equivalent_65536_by_32=budget/(65536*32),segments=records)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(),indent=2,allow_nan=False))
