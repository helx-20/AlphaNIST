"""Check unique evaluation labels, startup conditions and individual action mismatches."""
from copy import deepcopy
from pathlib import Path
import sys
import torch

from cool_suite import job,streams,NAMES,original,matched,reconcile


def test():
    assert set(NAMES.values())=={'direct55','reclose59'}
    for k in ('flowplain59','growplain59','direct54','reclose58','poolplain55'):
        try:
            job(None,'original',k,8741)
        except AssertionError:
            continue
        raise AssertionError(k)
    a=dict(parent='one',initial=['a','b'],first=[[1,2,3],[4,5,6]],entropy_on=1000,entropy_off=0,
           actions=[dict(seed=s,update=12,before=list(range(32)),after=list(range(32)),actions=list(range(32)))
                    for s in (68,69)])
    b=dict(deepcopy(a),start='one',entropy=0.,updates=1000)
    b['actions'][1]['actions'][12]=-1
    c=streams(a,b)
    assert not c[0]['actions'] and c[1]['actions']==[12] and c[1]['update']
    for k,v in [('first',[]),('start','other'),('initial',['b','a']),('entropy',.006)]:
        try:
            streams(a,dict(b,**{k:v}))
        except AssertionError:
            continue
        raise AssertionError(k)


if __name__=='__main__':
    test()
    if len(sys.argv)==2:
        torch.set_num_threads(2)
        root=Path(sys.argv[1])
        keys=['poolplain55','poolplain59','flowplain58','flowplain59']
        r,_,_=matched(root,{k:original(root,k) for k in keys},59000)
        for k in (55,58,59):
            print(k,reconcile(r,k,[x for x in keys if x.endswith(str(k))]))
    print('cooldown comparison anchors OK')
