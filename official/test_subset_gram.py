from subset_gram import cross,admission
from test_balance_meter import fp
from copy import deepcopy
from unittest.mock import patch
from types import SimpleNamespace
import sys
import numpy as np
from subset_select import select
from subset_config import TUNING
import torch


def test_admission():
    n=96
    r=np.random.default_rng(2940)
    shape=(4*n,32)
    t=r.integers(0,5,size=shape)
    w=r.uniform(.1,1.8,size=shape)
    f=r.random(shape)<.01
    a=r.normal(size=shape)
    aux=np.column_stack((w.sum(1),a.sum(1),(a*a).sum(1),*[(t==k).sum(1) for k in range(5)]))
    x=r.normal(size=(4*n,7))
    power=32*np.square(x).sum(1)+3
    c=np.arange(4*n).reshape(4,n)
    b=r.permutation(4*n).reshape(4,n)
    z=x-x.mean(0)
    e,proof=select(z@z.T,x,power,32,aux,f.sum(1),(f*w).sum(1),b,19,**TUNING)
    orders=dict(time=c,balance=b,subset=e)
    audit=dict(orders=orders,weight=w.sum(1),failures=f.sum(1),failed_weight=(f*w).sum(1),aux=aux,energy=power)
    groups={k:dict(entries=[dict(order=fp([torch.from_numpy(ids)]),failure=int(f[ids].sum()),
                                    mass=float(w[ids].sum())) for ids in q]) for k,q in orders.items()}
    cover=[]
    for j in range(5):
        hit=np.bincount(e.ravel(),minlength=4*n)==j
        cover.append(dict(count=int(hit.sum()),failed=[int(f[hit].sum()),0,0,0,0],
                          mass=[float((f*w)[hit].sum()),0,0,0,0],energy=float(power[hit].sum())))
    data=dict(audit=audit,groups=groups,selection=proof,coverage=cover,failed=int(f.sum()))
    with patch.dict(sys.modules,dict(target_training=SimpleNamespace(fingerprint=fp))):
        admission(data,n)
        for path in [('audit','orders','subset',(0,1)),('audit','failures',2),('audit','weight',1),
                     ('selection','groups',2,'observed',2),('coverage',0,'count'),
                     ('selection','multiplicity',0),('coverage',1,'mass',0),('coverage',3,'energy'),
                     ('selection','groups',1,'before',0),('selection','groups',0,'after',1),
                     ('selection','trace',1,3)]:
            copy=deepcopy(data)
            target=copy
            for k in path[:-1]:
                target=target[k]
            target[path[-1]]+=1
            try:
                admission(copy,n)
            except AssertionError:
                pass
            else:
                raise AssertionError(path)
    print('subset admission audit and eleven counterexamples passed')


def main():
    test_admission()
    torch.manual_seed(108)
    a=torch.randn(13,2,3,47)
    for i,r in enumerate(cross(a)):
        def check(field,t):
            torch.testing.assert_close(torch.tensor(r[field],dtype=torch.float64),t,rtol=1e-10,atol=1e-10)
        b=a.double()
        check('self',b[i]@b[i].transpose(-1,-2))
        check('other',sum(b[i]@u.transpose(-1,-2) for j,u in enumerate(b) if i!=j))
    print('all row and off-diagonal sums verified')


if __name__=='__main__':
    torch.set_num_threads(2)
    main()
