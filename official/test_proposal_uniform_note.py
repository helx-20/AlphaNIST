"""Check rendering and receipt guards without requiring the new simulation to have finished."""
from copy import deepcopy
import sys
from pathlib import Path
import numpy as np
from proposal_uniform_note import GATE,evidence,NEW,OLD,render,verify,TAGS,analyze,old_row,describe
from proposal_uniform_stats import concentration


def test(work):
    gen=np.random.default_rng(1745)
    data=evidence(work/'moment76both.json',GATE)
    groups={k:old_row(data['data'][k]) for k in TAGS[:2]}
    # A synthetic audit with one reference per batch, never serialized.
    a=gen.uniform(2.,5.,(288,3))
    r=gen.uniform(.75,2.,len(a))
    z=np.c_[a[:,0]/r,a[:,1:]*r[:,None]]
    t=groups['direct']=np.c_[np.ones(len(a)),a,z]
    m=concentration(z,r)
    d=dict(mode='formal',gate=GATE,source='sample',policy='example',old=OLD,new=NEW,minimum=.5,
           maximum=2.,reference=m,totals=t.tolist(),summary={k:describe(x) for k,x in groups.items()},
           stats=analyze(groups,reps=300))
    raw=dict(mode='formal',gate=GATE,policy='example',original=OLD,actual=NEW,backward='highest',
             count=288,detail=dict(reference=288),measure=t[:,:4].tolist())
    np.testing.assert_array_equal(verify(d,raw,'sample'),t)
    msg=render(d)
    assert '原风险表留出二' in msg and '三批分别重抽' in msg and '最大单局绝对值' in msg
    assert '不判方向' in render(dict(d,stats={'valid':False}))
    for trial in range(7):
        u=deepcopy(d)
        if trial==0:u['reference']['contributions'][1]['max_share']+=.02
        if trial==1:u['reference']['contributions'][2]['sum']*=.2
        if trial==2:u['reference']['ess']=289
        if trial==3:u['reference']['inverse_max']=2.1
        if trial==4:u['source']='wrong'
        if trial==5:u['totals'][3][1]+=2
        if trial==6:u['totals'][0][6]*=3.
        try:
            verify(u,raw,'sample')
        except AssertionError:
            continue
        raise AssertionError(f'accepted wrong field {trial}')
    print('Two old reports, uniform denominator, extreme contributions and rejections checked')


if __name__=='__main__':
    test(Path(sys.argv[1]))
