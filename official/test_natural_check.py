"""Split same-variant resets from continued episodes and verify delayed solver refresh detection."""
import torch
from natural_check import summarize,SENTINEL


def sample(marker):
    n,N=4,3
    end=torch.eye(n,N,dtype=torch.bool)
    end[3,0]=True
    age=torch.zeros((n+1,N),dtype=torch.long)
    for i in range(n):
        age[i+1]=torch.where(end[i],0,age[i]+1)
    mesh=torch.zeros_like(age)
    mesh[2:,1]=2
    mesh[4:,0]=1
    events=torch.zeros(n,N,6,dtype=torch.bool)
    events[:,:,4]=end
    a=torch.tensor(SENTINEL if marker else (.75,.75)).expand(n,N,2,2).clone()
    b=a.clone()
    b[end]=.75
    return dict(end=end,events=events,ages=age,mesh=mesh,before=a,after=b,marker=marker)


def test():
    for marker in (False,True):
        t=sample(marker)
        r=summarize(t,3,marker)
        assert [x['total'] for x in r['groups'].values()]==[8,2,2]
        assert r['first']['total']==3 and r['later']['total']==1
        assert r['groups']['no_reset']['both_default']==(0 if marker else 8)
        assert r['groups']['same_variant']['both_default']==2
        assert r['groups']['new_variant']['both_default']==2
    t['after'][0,0,1,0]=SENTINEL[0]
    t['after'][1,1,0,1]=.5
    r=summarize(t,3,True)
    a=r['groups']['same_variant']
    assert a['disagree']==[1,0] and a['both_default']==1 and a['kept_marker']==[[0,0],[1,0]]
    assert r['groups']['new_variant']['other']==[[0,1],[0,0]]
    for k,index,value in (('before',(1,2,1,0),.75),('mesh',(1,2),3),('ages',(2,2),0),
                          ('events',(0,0,0),True),('events',(1,1,4),False),('after',(0,1,1,1),float('nan'))):
        trial=sample(True)
        trial[k][index]=value
        try:
            summarize(trial,3,True)
        except AssertionError:
            continue
        raise AssertionError(k)
    print('Native and marker panels, solver lag and six broken records OK')


if __name__=='__main__':
    test()
