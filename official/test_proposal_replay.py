"""Validate the issue-time estimator by hand and against all eligible PPO terminals."""
import copy
import numpy as np

from proposal_replay import CAP,analyze,combine,project,describe,alternatives,eligible
from test_online_starts import test as simulate,reject


def run():
    # B=12. With q'/q=(1.5, .5, .5), cost denominator is 9, multiplier is 4/3.
    length=np.array([3,4,5])
    flags=np.array([[1,0,1],[1,0,0],[0,0,0],[0,0,1],[0,0,1]],bool)
    w=np.array([.5,2,1.25])
    row=project(length,flags,flags[-1],np.array([1.5,.5,.5]),w)
    trial=describe(row)
    assert trial['actions']==12
    np.testing.assert_allclose([trial['starts'],trial['no_success_starts'],trial['no_success_actions']],
                               [10/3,2/3,10/3])
    f=trial['failed']
    np.testing.assert_allclose([f['count'],f['mass'],f['square'],f['ess']],
                               [8/3,11/6,37/24,(11/6)**2/(37/24)])
    assert trial['later_safety']['ess']==0
    # Pool moments, not ESS values.
    rows=np.tile(row,(4,1))
    other=rows.copy()
    other[:,5::3]*=.1
    other[:,6::3]*=.01
    joint=combine([rows,other])
    np.testing.assert_allclose(joint['actual']['failed']['ess'],f['ess']*1.1**2/1.01)
    assert joint['actual']['no_success']['count_over_uniform']==1.
    start=np.array([49,50,51,400])
    result=np.array([1,2,3,0])
    np.testing.assert_array_equal(eligible(start,result,400),[True,True,False,False])
    result[1]=0
    reject(lambda:eligible(start,result,400))
    a,b=simulate()
    values,stats=analyze(a,b)
    assert len(stats['windows'])==3
    x=a['draw_summary']
    cells=a['slots']['cells']
    p,q,alt,hard=alternatives(cells,x)
    assert not hard[0].any() and hard[-1,0] and alt[-1,0]<q[-1,0]
    # No outcome after the last closed cohort can inform either score.
    end,_,slot,length,result,_,_=x['rows'].numpy().T
    start=end-length
    change=copy.deepcopy(x)
    change['rows'][start>=3200,4]=1
    for z,t in zip(alternatives(cells,change),(p,q,alt,hard),strict=True):
        np.testing.assert_array_equal(z,t)
    # Cross a refresh with a long episode and check start-version attribution.
    assert ((start<1950)&(end>1950)&(result>0)).any()
    limit=a['ticks']-CAP
    seen=(start<=limit)
    assert ((start>limit)&(result>=2)).any()
    assert values[0,0]==length[seen].sum()
    assert values[0,4]==((result>=2)&seen).sum()
    assert stats['excluded']['starts']==(~seen).sum()
    assert stats['windows'][0]['starts']==(start<1950).sum()
    assert stats['windows'][2]['last']==limit
    # Raw and loss weights on the eligible subset should match the trainer directly.
    bills=b['rows'].numpy()
    mask=bills[:,1]//len(a['first'])<=limit
    for j,k in [(0,4),(3,5)]:
        mass=bills[mask,k].astype(np.float32).astype(float)
        np.testing.assert_allclose(values[j,4:7],[len(mass),mass.sum(),mass@mass])
    bad=copy.deepcopy(x)
    bad['laws'][1,0]*=.99
    reject(lambda:alternatives(cells,bad))
    print('PROPOSAL_REPLAY_OK')


if __name__=='__main__':
    run()
