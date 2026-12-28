"""Reconstruct cold-start timing from per-lane resets. Zero is the first action after resume."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from dense_exposure import BANK,WIDTH,checked,digest
from return_reuse import eligible

from choice_index import windows,counts,compare,MEASURES,KINDS,GROUP,PROBS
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
        finish,length,starts,work=windows(reset,z,WIDTH,n*32)
        tb=counts(z,finish,length,n*32)
        assert tb['all'][...,0].sum()==len(z['coins'])<=starts<=tm['starts']
        assert tb['all'][:,:,1,0].sum()==z['coins'].sum()
        assert tb['first'][:,1:,:,0].sum()==tb['ready'][:,:2,:,0].sum()==0
        assert 0<work<=steps.sum()
        result.append(dict(seed=seed,starts=starts,steps=work,ranks=rank['record'],coverage=rank['coverage'],
                           archive=rank['tape'],states=len(z['write']),raw={k:v.tolist() for k,v in tb.items()}))
    all_tables={m:np.sum([r['raw'][m] for r in result],axis=0) for m in ('all','first','ready')}
    assert sum(x['starts'] for x in result)>0
    return dict(arm=arm,updates=n,parent=audit['parent'],actor=audit['model']['sha'],sha=digest(p),
                inputs={k:digest(Path(__file__).resolve().parent/k) for k in
                        ('choice_read.py','choice_index.py','dense_exposure.py','return_predict.py','return_reuse.py')},
                fields=MEASURES,categories=KINDS,groups=GROUP,probs8=PROBS,ranks=result,
                actions={k:compare(all_tables['all'],p) for k,p in PROBS.items()})


if __name__=='__main__':
    torch.set_num_threads(2)
    folder,arm,n=sys.argv[1:]
    print(json.dumps(review(Path(folder)/'target20/search',arm,int(n)),indent=2,allow_nan=False))
