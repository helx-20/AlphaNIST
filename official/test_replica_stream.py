"""Negative tests plus an optional replay of short screening runs without writing a fresh lock."""
from pathlib import Path
import sys
import torch
import numpy as np

from replica_stream import WIDTH,SIZE,compare,paired


def reject(f):
    try:
        f()
    except AssertionError:
        return
    raise AssertionError('a crossed pair was accepted')


def test():
    u=torch.arange(WIDTH+5,dtype=torch.float64)/(WIDTH+5)
    q=torch.full((SIZE,),1/SIZE,dtype=torch.float64)
    x=dict(seed=142,material='same',initial='A',u=u,slot=np.arange(len(u)),p=q,q=q)
    other=q.clone()
    other[0]+=1/SIZE/2
    other[1]-=1/SIZE/2
    y=dict(x,q=other,initial='B',u=u[:-2],slot=x['slot'][2:])
    assert compare(x,y)['common']==WIDTH+3
    for key,value in [('material','other'),('initial','A'),('seed',144),('q',q),
                      ('slot',x['slot']),('p',other),('u',u[:-2].roll(2))]:
        reject(lambda:compare(x,dict(y,**{key:value})))
    late=u.clone()
    late[WIDTH+1]=.2
    reject(lambda:compare(x,dict(y,u=late[:-2])))


if __name__=='__main__':
    torch.set_num_threads(2)
    test()
    if len(sys.argv)>1:
        root=Path(sys.argv[1])
        for name in ('pooltree','flowplain','flowtree','histplain','histlight','histtree'):
            result=paired(root,root,name,66,36)
            assert len(result['ranks'])==2 and all(v['common']>WIDTH for v in result['ranks'])
    print('paired reset streams checked')
