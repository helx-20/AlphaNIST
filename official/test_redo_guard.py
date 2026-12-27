"""Regression cases for the original illegal row, identity rows, RNG and parent seals."""
from pathlib import Path
import json
import torch
import redo_guard as guard
from redo_build import REPO,PRIOR,make,decision
from redo_source import parse,key
from redo_parent import validate


def reject(fn,*args):
    try:
        fn(*args)
    except (AssertionError,RuntimeError,KeyError):
        return
    raise AssertionError('accepted')


def check():
    torch.set_num_threads(4)
    state=torch.get_rng_state()
    x=torch.tensor([[1.,-1.,.4],[-7.579435348510742,9.118913650512695,-4.479617595672607],
                    [0.,0.,0.],[-30.,0.,-16.808],[-500.,5.,0.]],dtype=torch.float32)
    p=x.softmax(1)
    old=p[:,1:].double().sum(1)
    assert old[1]>1. and old[3]>1.
    fixed=guard.corrected(old,[x,x],[p,p])
    mask=old>1.
    assert torch.equal(fixed[~mask],old[~mask]) and not torch.equal(old,fixed)
    assert torch.equal(fixed[mask],1.-x[mask].double().softmax(1)[:,0])
    assert abs(float(fixed[1])-.9999999440244192)<1.e-15
    for v in [1.1,float('nan'),float('inf'),-1.,1.00000002]:
        q=old.clone()
        q[0]=v
        reject(guard.corrected,q,[x,x],[p,p])
    q=x.clone()
    q[1]=torch.tensor([1.,0.,1.])
    reject(guard.corrected,old,[x,q],[p,p])
    assert guard.corrected(fixed,[x,x],[p,p]) is fixed
    for t,old in PRIOR.items():
        raw,info=make(REPO,decision(REPO/'official'),t)
        assert info['prior']==old and info['linear']==(t=='meanredo')
        assert info['tag']==t and not info['shared'] and not info['bonus']
        ref=json.loads(raw['redo_reference.json'])['actions']
        guard.reference=lambda:ref
        for a in ref:
            s=a['seed']
            for i in range(32):
                b,z,h=a['before'][i],a['after'][i],a['actions'][i]
                guard.check(s,i,b,z,h)
                reject(guard.check,s,i,'x',z,h)
                reject(guard.check,s,i,b,'x',h)
                if i==0:
                    reject(guard.check,s,i,b,z,'x')
                else:
                    guard.check(s,i,b,z,'x')
            guard.check(s,32,a['update'])
            reject(guard.check,s,32,'x')
        for k in (72,76):
            for a in range(k+1,k+5):
                assert parse(key(k,t,a))==(k,t,a)
                reject(parse,key(k,t,a).replace(t,old))
    assert torch.equal(torch.get_rng_state(),state)
    print('PASS guarded FP64 repair, unchanged valid scores, first draw checks and isolated labels')


if __name__=='__main__':
    check()
