"""Reconstruct all eight cells of the primary change-in-change and validate transfer failures."""
import numpy as np
import torch
from dose_report import compare,design,TYPES
from dose_source import CELLS,STAGES,spec,validate,identical,STD,MULT


def check():
    assert list(CELLS)==['z76r76','z76p76','z76q76','z76r80','z76p80']
    assert sorted(k for t in STAGES.values() for k in t)==sorted(CELLS)
    actor={STD:torch.arange(1,9).float(),'layer':torch.tensor([7.,8.])}
    new=spec('z76q76',actor,'x')
    assert identical(new['actor_state_dict'][STD],actor[STD]*MULT) and actor[STD][-1]==8.
    for n in actor:
        wrong=spec('z76q76',actor,'x')
        wrong['actor_state_dict'][n][0]+=1.
        try:
            validate(wrong,new)
        except AssertionError:
            pass
        else:
            raise AssertionError('state mismatch accepted')
    assert actor['layer'][0]==7. and actor[STD][0]==1.
    rng=np.random.default_rng(3)
    shape=(5,5,53)
    s=rng.integers(0,17,size=shape)
    data={}
    for k in list(CELLS)+list(CELLS.values()):
        y=rng.integers(0,3,shape)
        data[k]={tag:y==j for j,tag in enumerate(TYPES[:3])}
    v=compare(data,s,200)
    assert v['family']==15
    col=list(CELLS)
    for j,tag in enumerate(TYPES[:3]):
        def direct(names):
            r,p,q,t,u=[int(data[k][tag].sum()) for k in names]
            return np.array([p-r,u-t,u-t-p+r,q-r,q-t])
        a=direct(col)
        b=direct([CELLS[k] for k in col])
        out=v['contrasts']
        for k,r in zip(('split76','split80','change','quad_updates','quad_steps'),(np.c_[a,b,a-b]),strict=True):
            for field,x in zip(('small','native','delta'),r,strict=True):
                z=out[k+'_'+field][tag]
                assert z['net']==x==sum(z['by_task'])==sum(z['by_bank'])
                np.testing.assert_allclose(z['pp'],x*100/s.size)
                np.testing.assert_allclose(z['joint'],z['pp']+z['se']*v['critical'][tag]*np.array([-1.,1.]))
    assert len(design()['change_delta'])==8


if __name__=='__main__':
    check()
    print('Frozen actor, three failure partitions, 15 paired contrasts and the eight-cell change passed')
