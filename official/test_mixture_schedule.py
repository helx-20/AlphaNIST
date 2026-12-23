"""Test different reset and step averages under changing lengths and evaluation-independent overlaps."""
from copy import deepcopy
import numpy as np
from mixture_schedule import AGES,METHOD,PLANS,schedule,check
from uniform_strength import mix,block,measure


def rejects(d):
    try:
        check(d)
    except AssertionError:
        return
    raise AssertionError('accepted wrong mixture summary')


def test():
    t=np.arange(40)%5
    p=.2/np.bincount(t)[t]
    x=np.linspace(.1,1.,len(t))
    x/=x.sum()
    q=np.stack([.5/len(t)+.5*r for r in (x,x[::-1],np.roll(x,5))])
    grid={}
    for j,ages in enumerate(AGES):
        for age in ages:
            h=np.stack((np.full(len(t),80),t+1,t%2))
            duration=80*(30+j*20+t*3)
            def entry(i):
                a=mix(q[j],i)
                return measure(block(p,a,h,duration),float((p/a).max()))
            grid[age]={METHOD:[entry(i) for i in range(7)]}
    sizes=[9000,5000,1200]
    doc=dict(stage_draws=sizes,plans={m:schedule(q,t,v,grid,sizes) for m,v in PLANS.items()})
    check(doc)
    rows=doc['plans']
    a,b=rows['quarter'],rows['staged']
    assert abs(a['per_draw']-.25)<1.e-12 and a['per_step']==b['per_step']==.25
    assert b['donor_counts']<b['per_draw']<b['per_step']
    assert b['pooled_tv']<b['weighted_tv']
    # Phase-wise ESS must not be added to obtain the combined ESS.
    assert abs(sum(v['budget']['ess_per_10k'][0]*len(v['age'])/5 for v in b['segments'])
               -b['budget']['ess_per_10k'][0])>1.e-9
    for key in ('per_draw','per_step','donor_counts','weighted_tv'):
        bad=deepcopy(doc)
        bad['plans']['staged'][key]+=.01
        rejects(bad)
    bad=deepcopy(doc)
    bad['plans']['quarter']['segments'][1]['budget']['ess_per_10k'][2]=0
    rejects(bad)
    print('step and opening weights, pooled variation and three-phase ESS verified')


if __name__=='__main__':
    test()
