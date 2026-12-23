"""Exact version-difference and common-prefix counterexamples."""
from copy import deepcopy
import numpy as np
import torch
from lag_stream import common
from lag_note import render
from contextlib import redirect_stdout
from io import StringIO
from lag_suite import ORDER,contrasts


def test():
    n=8192
    u=torch.arange(n).double()/n
    slots=torch.arange(n)%100
    tapes={m:(u[:n-i].clone(),(slots[:n-i]+5*i)) for i,m in enumerate(ORDER)}
    z=common(tapes,torch.arange(128)%5)
    assert z['size']==n-2 and all(r['same']==0 and r['task']==n-2 for r in z['pairs'].values())
    tapes[ORDER[2]][0][-1]=0.
    try:
        common(tapes,torch.arange(128)%5)
    except AssertionError:
        pass
    else:
        raise AssertionError('mismatched end of used RNG prefix')
    ids=np.tile(np.arange(24)//2,(5,5,1))
    panel={}
    for k,name in enumerate(ORDER):
        y=np.zeros_like(ids)
        y[...,:k+1]=1
        y[...,k+1:k+3]=2
        panel[name]=(y,np.where(y==2,375,100))
    d=contrasts(panel,ids,200)
    a,b,c=d['contrasts'].values()
    assert a['clean']['net']==b['clean']['net']==a['safety']['net']==25
    assert c['clean']['net']==50 and c['timeout']['net']==0
    buf=StringIO()
    law={'pairs':{k:dict(overlap=.8,cdf=.01) for k in z['pairs']}}
    with redirect_stdout(buf):
        render(d,dict(by_seed=[z,z]),law)
    assert '第三行' in buf.getvalue() and 'RJ45' in buf.getvalue() and '16,380' in buf.getvalue()
    panel[ORDER[1]]=deepcopy(panel[ORDER[0]])
    a=contrasts(panel,ids,200)['contrasts']['second_first']
    assert a['clean']['interval']==[0.,0.] and a['clean']['wins']==a['clean']['losses']==0


if __name__=='__main__':
    test()
    print('lagged-table alignment and paired signs checked')
