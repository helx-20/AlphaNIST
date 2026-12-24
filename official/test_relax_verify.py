"""Test archive separation and the full 32-step coefficient witness, without a simulator."""
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from relax_evidence import check
from relax_verify import build,TRAIN


def fixture():
    size=40*4096*32
    ranks=[]
    for s in (152,153):
        a=np.zeros((4,3,5,4))
        a[0,:,0,1]=[150,100,124]
        a[0,:,0,2]=size-a[0,:,0,1]
        a[1:,0,0,1]=75
        a[1:,1,0,1]=50
        a[1:,2,0,1]=62
        opt=dict(stats=a.tolist(),rows=size,source='d'*64,failed=75,loss_on_failures=62)
        ranks.append(dict(optimizer=opt,reference_terminal_weight=50,by_task=[[0,0,75]]+[[0,0,0]]*4,
                          raw_failures=75,seed=s,steps=size,branches=dict(copies=100)))
    return dict(code=TRAIN,method='finishpd',updates=40,entropy=0,arm='tree',seeds=[152,153],
                ranks=ranks,total=dict(steps=size*2),loss_rule='sqrt-split')


def reject(call,*args):
    try:
        call(*args)
    except AssertionError:
        return
    raise AssertionError('accepted invalid witness')


def run():
    d=fixture()
    check(d)
    for k,v in [('method','finishpc'),('code','b'*40),('entropy',.006),('updates',1000),('arm','control')]:
        reject(check,dict(d,**{k:v}))
    for k,v in [('failed',76),('rows',1),('source',''),('loss_on_failures',60)]:
        copy=deepcopy(d)
        copy['ranks'][0]['optimizer'][k]=v
        reject(check,copy)
    with TemporaryDirectory() as tmp:
        folder=Path(tmp)/'tools'
        proof=build(folder,True)
        assert proof==build(folder,False)
        sys.path.insert(0,str(folder))
        import relaxed_state,relaxed_release
        from finish_release import location
        assert relaxed_state.TRAIN==TRAIN
        assert location(folder,'finishpc')!=relaxed_release.location(folder,'finishpd')
        reject(location,folder,'finishpd')
        reject(relaxed_release.location,folder,'finishpc')
        with (folder/'relaxed_replay.py').open('ab') as f:
            f.write(b'\n')
        reject(build,folder,False)


if __name__=='__main__':
    run()
    print('PASS separate D coefficient witnesses and artifact roots')
