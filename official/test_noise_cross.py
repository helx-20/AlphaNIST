"""Exercise diagnostic-only actors without creating a screening lock or running a simulation."""
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

from catalog_suite import source
from five_banks import locate
from noise_cross import NATIVE,CROSS,build,validate,checkpoint,fixed
from policy_probe import STD,identical
from state_risk import digest,load


def reject(value,ref):
    try:
        validate(value,ref)
    except AssertionError:
        return
    raise AssertionError('accepted inconsistent diagnostic weights')


def test():
    states={k:{STD:torch.full((8,),.15+.04*i),'layer':torch.tensor([i+1.,-0.]),
               'count':torch.tensor(100*i)} for i,k in enumerate(NATIVE)}
    meta=dict(sha={k:k*8 for k in states},choice='a'*64)
    with TemporaryDirectory() as tmp:
        for k,(a,b) in CROSS.items():
            row=build(k,states,meta)
            f,h,check=checkpoint(Path(tmp),k,states,meta,True)
            assert h==digest(f) and checkpoint(Path(tmp),k,states,meta,False)[1]==h
            validate(check,row)
            assert identical(check['actor_state_dict'][STD],states[b][STD])
            assert identical(check['actor_state_dict']['layer'],states[a]['layer'])
            for field,alter in (('count',lambda x:x+1),('layer',torch.abs),(STD,lambda x:.9*x)):
                changed=deepcopy(row)
                changed['actor_state_dict'][field]=alter(changed['actor_state_dict'][field])
                reject(changed,row)
            changed=deepcopy(row)
            changed['diagnostic']['source_mean']=meta['sha'][b]
            reject(changed,row)
            changed=deepcopy(row)
            changed['optimizer_state_dict']={}
            reject(changed,row)


def archived(root):
    # Two previously trained arms as a fixture. The actual seven-way lock is never read or written here.
    files={'old':locate('original','official')[0]}
    for k,m in [('w','flowplain'),('u','poolplain')]:
        for age in (58,59):
            files[k+str(age)]=source(root,m+str(age))[0]
    states={k:load(f)['actor_state_dict'] for k,f in files.items()}
    meta=dict(sha={k:digest(f) for k,f in files.items()},choice='historical fixture')
    with TemporaryDirectory() as tmp:
        for k in CROSS:
            s=checkpoint(Path(tmp),k,states,meta,True)[2]
            states[k]=s['actor_state_dict']
        result=fixed(root,states)
        assert result['n']==9600
        print('Archived CPU inputs checked',result['n'],len(result['cells']))


if __name__=='__main__':
    torch.set_num_threads(2)
    test()
    if len(sys.argv)==2:
        archived(Path(sys.argv[1]))
    print('PASS scale exchange, class of tensor, signed zero, provenance and optimizer rejection')
