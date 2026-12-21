"""Check follow-up eligibility, event tiers and fractional descendants by hand."""
import numpy as np
from split_sources import rows,propagate


def test():
    x=[]
    end=[]
    safe=[]
    def event(t,age,fan,tier,prior,parent,outcomes):
        group=len(x)+1
        assert len(outcomes)==fan
        for i,(code,safety) in enumerate(outcomes):
            x.append((t,0,age,prior/fan,parent,group,int(i>0),tier,.85,1 if i else 0,.1))
            end.append(code)
            safe.append(safety)
        for i in range(fan-1):
            x.append((t,0,age,2,0,group,2,tier,.01,0,0))
            end.append(2*(t+2))
            safe.append(False)
    # Event at 8. Source fails on action five, new child splits twice.
    event(8,4,2,2,1,0,[(2*13+1,True),(-16,False)])
    # Four children of segment 2. The 8-way request was limited by capacity.
    event(16,12,4,8,.5,2,[(2*22,False),(-24,False),(2*354+1,False),(2*17+1,True)])
    # The 1/16 floor now limits segment 5 to two.
    event(24,20,2,8,.125,5,[(2*29+1,True),(2*30,False)])
    # At 392 both children have complete first-five follow-up. The
    # remaining horizon is too long for the terminal analysis in both lanes.
    event(392,7,2,4,1,0,[(0,False),(2*393+1,True)])
    x=np.array(x,np.float32)
    end=np.array(end)
    safe=np.array(safe)
    v=propagate(x[:,4].astype(int),x[:,3],end,safe,(end>0)&(end%2==1)&~safe)
    np.testing.assert_array_equal(v[1],[.375,.25,.375,0])
    np.testing.assert_array_equal(v[4],[.5,0,.5,0])
    np.testing.assert_array_equal(v[-3],[0,0,0,1])
    d=rows(x,end,safe,400,8)
    assert len(d)==4
    def get(tier,fan):
        z,=[k for k in d if k['tier']==tier and k['fan']==fan]
        return z
    a=get(2,2)
    assert not a['repeat'] and a['copy_safety']==.375 and a['copy_timeout']==.25
    assert a['source_first5']==a['source_safety']==a['copy_missed_source_hit']==1
    b=get(8,4)
    assert b['repeat'] and b['copy_safety']==1.5 and b['copy_timeout']==1
    assert b['copy_first5']==b['copy_hit_source_missed']==1
    assert b['reduced_by_pool']==4 and not b['reduced_by_floor']
    c=get(8,2)
    assert c['repeat'] and c['reduced_by_floor']==6 and not c['reduced_by_pool']
    last=get(4,2)
    assert last['copy_first5']==1 and last['eligible_events']==last['copy_safety']==0
    for i,code in [(0,0),(5,2*353+1),(1,-12)]:
        wrong=end.copy()
        wrong[i]=code
        try:
            rows(x,wrong,safe if i else np.zeros_like(safe),400,8)
        except AssertionError:
            pass
        else:
            raise AssertionError('Bad follow-up or clock accepted')


def generated():
    # Independently walk a generated forest from each leaf to all its ancestors.
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import torch
    from test_tree_split import simulate
    torch.set_num_threads(1)
    with TemporaryDirectory() as folder:
        for clock in (8,32):
            base=Path(folder)/f'panel{clock}'
            count,_=simulate(base,0,n=500,ticks=1280,period=clock)
            a=torch.load(str(base)+'-0.pt',map_location='cpu',weights_only=True)
            x=a['rows'].numpy()
            end=a['end'].numpy()
            safe=a['safety'].numpy()
            cols=rows(x,end,safe,1280,clock)
            assert sum(r['copies'] for r in cols)==count
            expected=np.zeros((len(x),4))
            parent=x[:,4].astype(int)
            weight=x[:,3]
            for leaf in np.flatnonzero(end>=0):
                category=3 if end[leaf]==0 else 0 if safe[leaf] else 1 if end[leaf]%2 else 2
                j=leaf
                while j>=0:
                    expected[j,category]+=weight[leaf]/weight[j]
                    j=parent[j]-1
            values=propagate(parent,weight,end,safe,(end>0)&(end%2==1)&~safe)
            np.testing.assert_array_equal(values,expected)
            for code,label in enumerate(('source','copy')):
                eligible=(x[:,6]==code)&(x[:,0]+350-x[:,2]<=1280)
                assert sum(r[label+'_safety'] for r in cols)==expected[eligible,0].sum()
                assert sum(r[label+'_timeout'] for r in cols)==expected[eligible,1].sum()


if __name__=='__main__':
    test()
    generated()
    print('PASS')
