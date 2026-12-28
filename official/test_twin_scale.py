"""Check endpoint provenance, 0.6 policy transform and interaction arithmetic."""
import torch
import numpy as np
from twin_scale import stamp,spec,STD,CELLS,label,original,baseline
from twin_scaled_stats import compare,START,CELLS as ALL,SEED
from twin_compare import NAMES


def run():
    src={STD:torch.arange(1.,9.),'mu':torch.linspace(0.,1.,8)}
    for k,m in CELLS.items():
        assert stamp(k)['stage']==m
        assert label(m)==('s92plain92' if m=='plain' else 'w92'+m+'92')
        z=spec(k,src,'ab')
        assert z['diagnostic']==dict(key=k,name=label(m),source='ab',multiplier=.6)
        y=z['actor_state_dict']
        assert torch.equal(y[STD],src[STD]*.6) and torch.equal(y['mu'],src['mu'])
        assert not any(y[c].data_ptr()==src[c].data_ptr() for c in src)
    x=[3,10,2,1,4,8,12,26]
    slots=np.broadcast_to(np.arange(32)//3,(5,5,32))
    fake={k:{'clean':np.broadcast_to(np.arange(32)<n,slots.shape)} for k,n in zip([START,*ALL],x,strict=True)}
    r=compare(fake,slots,100)
    assert r['family']==9 and r['seed']==SEED
    assert list(r['items'])==list(NAMES)
    assert list(r['successes'].values())==[a*25 for a in x]
    np.testing.assert_allclose([s['pp'] for s in r['items'].values()],
                               np.array([8,18,4,14,10,3,7,11,25])*100/32)
    assert r['items']['interaction']['se']>0
    print('TWIN_SCALE_OK',len(CELLS),len(ALL)+1,r['family'])


if __name__=='__main__':
    run()
