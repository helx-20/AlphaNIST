"""Occurrence classes are local to a bank and task. The CI is over initial slots."""
from plateau_turnover import classify,categories,rows
import numpy as np
from dense_compare import draw_by_task

def test_turnover():
    slots=np.tile(np.array([4,4,4,6,7,7,8,9]),(5,5,1))
    f=np.zeros_like(slots,dtype=bool)
    f[0,0,[0,2,6]]=True
    f[1,0,1]=True
    f[1,1,5]=True
    k=categories(f,slots)
    assert k[0,0].tolist()==[0,1,0,3,2,2,0,3]
    assert k[1,0].tolist()==[1,0,1,3,2,2,3,3]
    assert k[0,1].tolist()==[2,2,2,3,2,2,3,3]
    assert k[1,1].tolist()==[2,2,2,3,1,0,3,3]
    _,w=classify(f,slots)
    assert w[0,0,:4].tolist()==[[.5,.5,0],[1,0,0],[.5,.5,0],[0,0,1]]
    assert w[1,0,1].tolist()==[0,1,0]
    obs=np.broadcast_to(f[...,None,None],f.shape+(3,2)).copy()
    obs[0,0,[1,3,4],1,0]=True
    obs[0,0,[0,2],1,0]=False
    obs[1,0,1,1,1]=False
    obs[...,2,:]=False
    out=rows(f,slots,obs,'ABC',(85,86),draw_by_task,300)
    a,b=out['groups']['B']
    assert a['peer_saved_lost']==[[1,1,0],[1,1,1]]
    assert b['peer_saved_lost']==[[0,1,0],[0,0,0]]
    assert a['recovered']==[2,0,0,0,0] and a['net']==[-1,0,0,0,0]
    assert b['net']==[1,0,0,0,0]
    assert np.array(a['failed_by_initial']).sum(1).tolist()==[3,1,1,1]
    r=out['estimates']['items']
    assert r['A']['joint'] is None and r['A']['pp']==r['B']['pp']==0
    assert r['B']['se']>0 and r['C']['pp']==2.5
    # Validate directly against a per-age difference at each bootstrap replicate.
    delta=draw_by_task((f[...,None].astype(int)-obs[...,1,:]),slots,300)
    np.testing.assert_allclose(delta.mean((0,2)).std(ddof=1),r['B']['se'])
    for x in (obs.astype('i8'),obs[...,0],obs[:4]):
        try:
            rows(f,slots,x,'ABC',(85,86),draw_by_task,300)
        except AssertionError:
            pass
        else:
            raise AssertionError
if __name__=='__main__':
    test_turnover()
    print('turnover membership and paired bootstrap OK')
