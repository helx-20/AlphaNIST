"""Reject use of the target trial itself or a different slot, task or bank."""
import numpy as np
from peer_history import peers,states,tables,GROUPS
from test_seed_selection import reject


def check():
    rng=np.random.default_rng(17)
    slots=rng.integers(0,6,(3,5,24))
    y53=rng.integers(0,4,slots.shape)
    group,n=peers(slots,y53,4)
    for b,t,i in np.ndindex(slots.shape):
        siblings=[j for j in range(24) if slots[b,t,i]==slots[b,t,j] and i//4!=j//4]
        values=y53[b,t,siblings]
        assert len(siblings)==n[b,t,i]
        expect=0 if not siblings else 3 if max(values)>=2 else 2 if max(values)>0 else 1
        assert group[b,t,i]==expect
    a=np.array([[[9,9,9,8,8,7]]])
    state=np.array([[[2,3,0,1,0,1]]])
    g,k=peers(a,state,2)
    assert g.tolist()==[[[1,1,3,1,2,0]]] and k.tolist()==[[[1,1,2,1,1,0]]]
    state[:,:,:2]=0
    newer,_=peers(a,state,2)
    assert newer[0,0,2]==1 and np.array_equal(newer[:,:,:2],g[:,:,:2])
    y=np.array([0,0,1,2])
    t=np.array([100,101,1,375])
    assert states(y,t).tolist()==[0,1,2,3]
    reject(lambda:states(y,t-1))
    reject(lambda:peers(a,state,5))
    b=rng.integers(0,4,slots.shape)
    c=rng.integers(0,4,slots.shape)
    z=tables(b,c,group,n)
    for j,key in enumerate(GROUPS):
        s=z['groups'][key]
        old=b[group==j]
        end=c[group==j]
        assert s['n']==len(old)
        assert s['clean']==int((end<2).sum()-(old<2).sum())
        assert s['entered_timeout']==int(((old!=3)&(end==3)).sum())
        assert s['left_timeout']==int(((old==3)&(end!=3)).sum())
        assert s['timeout']==s['entered_timeout']-s['left_timeout']
        assert s['by100']==int((end==0).sum()-(old==0).sum())
    full=tables(b,b,group,n)['all']
    assert full['n']==b.size and full['entered_timeout']==full['left_timeout']==0
    reject(lambda:tables(b,c,group,n*0))


if __name__=='__main__':
    check()
    print('PEER_HISTORY_OK')
