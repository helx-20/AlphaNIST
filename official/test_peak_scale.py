"""Check endpoint provenance, 0.6 policy transform and model pairing."""
import torch
import numpy as np
from peak_scale import stamp,spec,STD,CELLS,label,original
from peak_scale_panel import CELLS as ALL



def run():
    src={STD:torch.arange(1.,9.),'mu':torch.linspace(0.,1.,8)}
    for k,m in CELLS.items():
        assert stamp(k)['stage']==m
        assert label(m)=='w92'+m+'91'
        z=spec(k,src,'ab')
        assert z['diagnostic']==dict(key=k,name=label(m),source='ab',multiplier=.6)
        y=z['actor_state_dict']
        assert torch.equal(y[STD],src[STD]*.6) and torch.equal(y['mu'],src['mu'])
        assert not any(y[c].data_ptr()==src[c].data_ptr() for c in src)
    assert len(ALL)==2 and list(ALL)[-1:]==list(CELLS)
    from peak_scale_panel import transfer
    f=lambda z:{k:z==i for i,k in enumerate(('clean','safety','timeout'))}
    left=np.arange(30).reshape(2,5,3)%3
    right=(left+1)%3
    record=transfer(f(left),f(right))
    assert record==[[[0,2,0],[0,0,2],[2,0,0]]]*5
    print('PEAK_SCALE_OK',list(CELLS))


if __name__=='__main__':
    run()
