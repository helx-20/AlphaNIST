"""Diagnose repeated all-scale failures without retaining or selecting test starts."""
from pathlib import Path
from collections import Counter
import json,sys
import numpy as np
import torch
from apex_ceiling import inspect,HERE,digest,TASKS,KEYS,GROUPS,RATES

SRC='apexCeiling97.json'
HASH='965432c3d1c4fa723024184c92c282b4be4d77f1b5c9c421125bf49cf844c153'


def profile(y,slots,clock):
    assert y.shape==clock.shape==(*slots.shape,4)
    assert np.isin(y,np.arange(6)).all() and ((clock>0)&(clock<=375)).all()
    forced=np.all(GROUPS[y]==1,-1)
    never=(y>0).all(-1)
    a=(clock==1).all(-1)
    same=(clock==clock[...,0,None]).all(-1)
    counts=[]
    frequencies=Counter()
    for i,name in enumerate(TASKS):
        out=Counter()
        for b in range(5):
            s=slots[b,i]
            h=never[b,i]
            for j in np.unique(s[h]):
                member=s==j
                hits=member&h
                n=int(member.sum())
                f=int(hits.sum())
                assert 0<f<=n
                frequencies[n,f]+=1
                out['observed']+=n
                out['common']+=f
                out['slots']+=1
                if n==1:
                    out['single']+=1
                elif n==f:
                    out['always']+=1
                    out['always_cases']+=f
                else:
                    out['sometimes']+=1
                    out['sometimes_cases']+=f
                if np.all((clock[b,i,member]==1)&(GROUPS[y[b,i,member]]==1)):
                    out['first_force_only']+=1
                    out['first_force_only_cases']+=f
                if n==f and np.all((clock[b,i,member]==1)&(GROUPS[y[b,i,member]]==2)):
                    out['first_other_only']+=1
                    out['first_other_only_cases']+=f
                elif n==f and np.all((clock[b,i,member]==1)&(GROUPS[y[b,i,member]]>0)):
                    assert np.all(GROUPS[y[b,i,member]]<3)
            for key,x in [('first',a&never),('first_force',a&forced),
                          ('same_force_time',forced&same),('by_five',never&(clock<=5).all(-1)),
                          ('by_32',never&(clock<=32).all(-1))]:
                out[key]+=int(x[b,i].sum())
        assert out['slots']==out['always']+out['sometimes']+out['single']
        assert out['common']==out['always_cases']+out['sometimes_cases']+out['single']
        assert out['by_32']>=out['by_five']>=out['first']>=out['first_force']
        counts.append(out)
    total=sum(counts,Counter())
    assert total['common']==int(never.sum())==sum(f*v for (n,f),v in frequencies.items())
    assert total['observed']==sum(n*v for (n,f),v in frequencies.items())
    return dict(tasks=dict(zip(TASKS,counts,strict=True)),totals=total,
                visits_and_failures=[[n,f,v] for (n,f),v in sorted(frequencies.items())])


def run(root):
    assert digest(HERE/SRC)==HASH
    info,y,slots,t=inspect(root,True)
    assert json.loads(json.dumps(info))==json.loads((HERE/SRC).read_bytes())
    d=profile(y,slots,t)
    a=info['totals']
    assert a['persistent_slots']==d['totals']['slots'] and a['oracles'][3]==d['totals']['common']
    for r in info['tasks']:
        q=d['tasks'][r['name']]
        assert r['persistent_slots']==q['slots'] and r['oracles'][3]==q['common']
    d['source']=HASH
    return d


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,indent=2))
