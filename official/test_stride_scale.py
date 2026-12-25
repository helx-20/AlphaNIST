"""Match the grid implementation exactly without altering the parent actor."""
from pathlib import Path
import torch
from stride_scale import AGES,CARDS,key,filename,spec,path,STD,MULT,identical
from noise_grid import CARDS as old_cards,build,key as base_key


def reject(fn,*args):
    try:
        fn(*args)
    except AssertionError:
        return
    raise AssertionError('accepted')


assert key(84)==base_key('o',3) and key(84,False)==base_key('o',5)
assert list(CARDS)==old_cards['o'] and MULT==.6
s={STD:torch.linspace(.1,1.,8),'other':torch.arange(12)}
prior=s[STD].clone()
expected=build(key(84),s)['actor_state_dict']
for a in AGES[1:]:
    z=spec(s,'0'*64,a)
    assert all(identical(x,z['actor_state_dict'][k]) for k,x in expected.items())
    assert identical(prior,s[STD]) and z['diagnostic']['name']==f'a{a+1}ppo{a}'
    z['actor_state_dict']['other'][0]=333
    assert s['other'][0]==0
    assert path(Path('.'),a).name==f'model_{a}000.pt' and filename(a).name==f'strideScale{a}.json'
for a in (True,84.,83,89,97,-1):
    reject(key,a)
reject(spec,s,'',84)
reject(spec,{STD:torch.ones(7)},'',88)
reject(spec,{STD:torch.zeros(8)},'',92)
reject(spec,{STD:torch.full((8,),float('inf'))},'',96)
print('grid match, ages, device order, immutability and invalid scale checks passed')
