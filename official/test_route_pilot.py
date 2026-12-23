"""The safety lead excludes crossings in the last six steps. Retain shifted lane indices."""
import numpy as np
from route_pilot import coverage,match


def test_lead():
    lengths=np.array([1,2,6,7,8,375])
    score=np.zeros(lengths.sum(),np.float32)
    offsets=np.r_[0,lengths.cumsum()[:-1]]
    score[offsets]=[.9,.5,.6,.6,.2,.5]
    score[offsets[4]+1]=.58
    score[offsets[5]+369]=.99
    y=np.array([0,1,2,0,1,2])
    row=coverage(score,lengths,y,[.5])['levels'][0]
    assert row['initial']==dict(n=3,outcomes=[2,0,1])
    assert row['any']==dict(n=5,outcomes=[2,1,2])
    assert row['early']==dict(n=2,outcomes=[1,1,0])


def test_mixed():
    scores=np.array([.1,.5,.8,.7,.1,.9,.8,.4],np.float32)
    def data(missing,outcomes):
        lane=np.delete(np.arange(8),missing)
        spec={k:'same' for k in ('old','risk','bank','seed','split','source')}
        s=dict(spec=spec,initial='same')
        t=dict(lane=lane,start=scores[lane],slot=lane+2,task=lane//2,y=np.array(outcomes)[lane],
               length=np.full(len(lane),5),trace=dict(initial_new=scores[lane]>.5))
        return s,t
    old=[0,2,2,0,1,0,1,0]
    new=[0,1,0,2,0,2,0,0]
    actual=np.where(scores>.5,new,old)
    r=match(data(4,old),data(5,new),data(6,actual),.5)
    assert r['common']==5 and r['at_start_new']==2
    assert r['vs_old']['gains']==r['vs_old']['losses']==1
    assert r['vs_start_prediction']['gains']==r['vs_start_prediction']['losses']==0
    assert r['length_mismatch']==0
    actual[7]=2
    r=match(data(4,old),data(5,new),data(6,actual),.5)
    assert r['vs_start_prediction']['losses']==1 and r['initially_old']['net']==-1


if __name__=='__main__':
    test_lead()
    test_mixed()
    print('PASS route pilot')
