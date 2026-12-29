"""Check endpoint provenance, 0.6 policy transform and three ages."""
import torch
import numpy as np
from cool_scale import stamp,spec,STD,CELLS,label,original
from cool_scale_panel import CELLS as ALL



def run():
    src={STD:torch.arange(1.,9.),'mu':torch.linspace(0.,1.,8)}
    for k,m in CELLS.items():
        assert stamp(k)['stage']==m
        assert label(m)=='h96'+m+'96'
        z=spec(k,src,'ab')
        assert z['diagnostic']==dict(key=k,name=label(m),source='ab',multiplier=.6)
        y=z['actor_state_dict']
        assert torch.equal(y[STD],src[STD]*.6) and torch.equal(y['mu'],src['mu'])
        assert not any(y[c].data_ptr()==src[c].data_ptr() for c in src)
    assert len(ALL)==9 and list(ALL)[-3:]==list(CELLS)
    print('COOL_SCALE_OK',list(CELLS))


if __name__=='__main__':
    run()
