"""Only the eight action scales may change."""
import torch
from clock_scale import spec,CELLS,STD,MULT,stamp,metadata
from noise_cross import validate
from policy_probe import identical

base={STD:torch.arange(8,dtype=torch.float32)*.1+.1,'mu':torch.arange(17)}
orig={k:t.clone() for k,t in base.items()}
for key,m in CELLS.items():
    out=spec(key,base,'a'*64)
    assert out['diagnostic']['name']=='w88'+m+'88'
    assert out['diagnostic']['multiplier']==MULT
    assert metadata(key).name=='clockScale97'+m+'.json'
    assert stamp(key)['stage']==m
    assert all(identical(t,orig[k]) for k,t in base.items())
    assert identical(out['actor_state_dict'][STD],base[STD]*.6)
    assert identical(out['actor_state_dict']['mu'],base['mu'])
    validate(out,spec(key,base,'a'*64))
    for name in base:
        bad=spec(key,base,'a'*64)
        bad['actor_state_dict'][name][0]+=1
        try:
            validate(bad,out)
        except AssertionError:
            continue
        raise ValueError(name)
print('CLOCK_SCALE_OK')
