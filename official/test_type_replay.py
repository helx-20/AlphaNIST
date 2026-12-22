"""Synthetic capacity, source alignment and post-hoc loss tests."""
import numpy as np

from type_replay import NEAR, capacities, describe, overlaps, proposal


def test():
    n=400
    ids=np.tile(np.arange(n),(3,1))
    c=np.tile(np.linspace(.99,.01,n),(3,1))
    age=np.broadcast_to(np.arange(1,4)[:,None],ids.shape)
    coins=np.zeros((3,5,n//4),dtype=int)
    for available,grants in [(0,[0,0,0,0]),(4,[2,0,0,0]),(20,[2,2,2,2]),
                             (24,[4,2,2,2]),(32,[4,4,2,2])]:
        cell=np.zeros_like(ids)
        cell[:,:4]=NEAR*5
        cell[:,8:8+available]=NEAR*5
        tr={}
        m=proposal(cell,age,ids,c,coins,False,True,trace=tr)
        request,fan,pool,lost=m
        assert request[0,:8].tolist()==[4,4,2,2,2,2,2,2]
        assert fan[0,:4].tolist()==grants
        assert pool[0,4:8].sum()==0 and not (pool&(fan>0)).any()
        assert not pool[1:,pool[0]].any()
        assert not (request[1:,fan[0]==4]>0).any()
        check=capacities(tr,request,fan,cell)
        used=sum(max(0,v-1) for v in grants)
        assert check['near_slots'][0]==[0,0,available,available//4,8,used]
        assert check['by_tag'][NEAR]['copies']==int(lost[cell==NEAR*5].sum())
        fixed=proposal(cell,age,ids,c,coins,False,True,False,fixed=tr['mass'],relax=True)
        for given,same in zip(m[:2],fixed[:2],strict=True):
            np.testing.assert_array_equal(given,same)
        assert fixed[2][0,cell[0]==NEAR*5].sum()==0
        if available:
            assert np.any(fixed[2]!=pool)
        broad=proposal(cell,age,ids,c,coins,False,False)
        ov=overlaps(broad[1],fan,ids,cell==NEAR*5)
        assert ov['same_fan']<=ov['same_point']<=ov['first']
        assert ov['common_origins']<=ov['origins_second']
        same=proposal(cell,age,ids,c,coins,True,False,False)
        assert not same[0][:,4:].any()
        assert not same[2][:,:8].any()
        lab=np.ones_like(ids)
        snapshot=describe(*same,ids,lab,age,age,age>0)
        assert snapshot['expected_draws']==[0.,24.,0.]
        assert snapshot['expected_origins']==[0.,32*(1-.75**3),0.]
        assert snapshot['lost']==[0,8,0]
        assert snapshot['selected']==[0,4,0]
        assert snapshot['events']==12
        if available==4:
            diag=describe(*m,ids,lab,age,age,(cell==NEAR*5)&(age==1))
            assert [diag[k] for k in ['four_to_two','four_to_zero','two_to_zero']]==[1,1,2]
    assert proposal(cell,age*0,ids,c,coins,False,True)[0].sum()==0
    for kw in ({'relax':True},{'fixed':tr['mass']},{'fixed':np.ones_like(ids)*3,'retire':False}):
        try:
            proposal(cell,age,ids,c,coins,False,False,**kw)
        except AssertionError:
            continue
        raise AssertionError(kw)
    print('TYPE_REPLAY_OK')


if __name__=='__main__':
    test()
