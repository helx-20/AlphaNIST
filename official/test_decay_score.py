from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from decay_data import folder,install,new_job
from decay_score import compute,direction,grid,profile
from search_scoring import confirmation
from state_risk import digest


def reject(fn):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError('unexpected acceptance')


def test_score():
    slots=np.tile(np.arange(8)//2,(5,5,1))
    ys={k:np.zeros_like(slots) for k in grid()}
    for k in ('long66','long70','long72'):
        ys[k][:]=1
    for k in ('ordinary66','ordinary70','ordinary72'):
        ys[k][...,::2]=1
    q=compute(ys,slots,100)
    assert q['matched_direction']=='long'
    assert q['counts']['long-history']['net']==[200,200,200]
    assert q['intervals']['history-ordinary']['macro']['interval']==[-50.,-50.]
    assert q['intervals']['long-ordinary']['macro']['interval']==[50.,50.]
    tags=np.broadcast_to(np.arange(5)[None,:,None],slots.shape).copy()
    tags[:,0,:4]=30
    ids=slots+np.arange(5)[None,:,None]*4
    d=profile(ys,ids,tags,q,100)['long-history']
    assert d['cells'][30]['net']==[20,20,20] and d['cells'][30]['per_pair']==20
    assert d['focus']['pp']==10 and d['rest']['pp']==90
    assert d['focus']['interval'][0]<10<d['focus']['interval'][1]
    assert d['cells'][7]['net']==[0,0,0]
    reject(lambda:profile(ys,slots,tags,q,100))
    tags[0,0,0]=0
    reject(lambda:profile(ys,ids,tags,q,100))
    ys['long70'][:]=0
    q=compute(ys,slots,100)
    assert q['matched_direction']=='unresolved' and q['counts']['long-history']['net']==[200,0,200]
    assert direction([-1,-2,-3],[-.05,-.01])=='history'
    for d,v in (([1,1,1],[0,.2]),([-1,1,1],[.02,.08]),([-1,-1,-1],[-.4,.01])):
        assert direction(d,v)=='unresolved'
    extra=np.zeros((5,5,4096),int)
    reject(lambda:confirmation({k:extra for k in ('start','c1','m1','c2','m2')},extra))
    reject(lambda:compute({k:x[:-1] for k,x in ys.items()},slots[:-1],100))


def test_read_only():
    with TemporaryDirectory() as name:
        root=Path(name)
        a,b=root/'src',root/'dest'
        a.write_bytes(b'data')
        install(a,b,digest(a))
        assert a.read_bytes()==b.read_bytes()
        a.write_bytes(b'other')
        reject(lambda:install(a,b,digest(a)))
        assert b.read_bytes()==b'data'
        reject(lambda:folder(root,2480000))
        reject(lambda:new_job(root,'history66',8741))


if __name__=='__main__':
    test_score()
    test_read_only()
    print('DECAY_SCORE_OK')
