"""Reconstruct cold-start timing from per-lane resets. Zero is the first action after resume."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from dense_exposure import BANK,WIDTH,checked,digest
from return_reuse import eligible

RULES={'backmild':(80,84000),'lateback':(82,88000),'stayback':(82,88000)}


def review(root,arm,n):
    assert n in (36,4000)
    seed0,stage=RULES[arm]
    name=arm.capitalize()+f'GrowplainS{seed0}U{n}'
    p=Path(name+'.json')
    audit=json.loads(p.read_bytes())
    assert audit['stem']==name and audit['age']==stage+n and audit['method']=='growplain'
    assert audit['entropy_on']==n and audit['entropy_off']==audit['solver_faults']==0
    assert audit['bank']==BANK and audit['ticks']==n*32
    result=[]
    for rank,seed in zip(audit['ranks'],[seed0,seed0+1],strict=True):
        place=root/name
        assert rank['seed']==seed
        control=checked(place/f'control-{seed}.pt',rank['record'])
        proof=checked(place/f'pool-{seed}.pt',rank['tape'])['recovery']
        failures=checked(place/f'coverage-control-{seed}.pt',rank['coverage'])['rows'].numpy()
        reset=control['draw_summary']['resets'].numpy()
        tasks=control['slots']['cells'].numpy()%5
        assert len(reset)==rank['completed']+WIDTH and len(failures)==rank['raw_failures']
        tm={}
        z=eligible(reset,failures,proof['rows'].numpy(),WIDTH,n*32,tasks,seed,timeline=tm)
        a=rank['recovery']
        assert z['events']==a['events'] and z['writes']+z['short']==a['slots_written']
        assert z['played']==tm['played']==a['played'] and z['unplayed']==a['last_unplayed']
        assert z['offered_all']==tm['eligible']==sum(sum(t) for t in a['starts'][2:])
        assert tm['starts']==sum(map(sum,a['starts']))
        assert 10<=tm['first_permitted']<=tm['first_offer']<=tm['first_play']<n*32
        steps=np.asarray(a['per_group'])[:,:,0].sum(1)
        assert steps.sum()==n*32*WIDTH==rank['steps']
        result.append(dict(seed=seed,**tm,restart_steps=int(steps[2]),steps=int(steps.sum()),
                           unplayed=z['unplayed'],writes=z['writes'],clears=z['short']))
    total={k:sum(r[k] for r in result) for k in ('starts','eligible','played','steps','restart_steps')}
    return dict(arm=arm,updates=n,parent=audit['parent'],actor=audit['model']['sha'],sha=digest(p),
                ranks=result,total=total,eligible_rate=total['eligible']/total['starts'],
                played_rate=total['played']/total['starts'],step_rate=total['restart_steps']/total['steps'])


if __name__=='__main__':
    torch.set_num_threads(2)
    folder,arm,n=sys.argv[1:]
    print(json.dumps(review(Path(folder)/'target20/search',arm,int(n)),indent=2,allow_nan=False))
