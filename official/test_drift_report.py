import numpy as np
import torch
from drift_stats import mass,describe,compare
from drift_plan import RULES
from drift_report import check_replay


def run():
    # An episode can contribute unsafe copies from two instants at the same slot.
    m=mass(np.array([0,0,1,2]),np.array([2,4,2,8]),np.array([1,2,2,0]))
    assert m=={'failed_resets':2,'sum':2.,'sum_squares':2.,'effective_count':2.}
    assert mass(np.arange(4),np.ones(4),np.zeros(4))['effective_count'] is None
    rows=np.array([[j,r,r%5,r,0,1,2,1,0] for r in range(96) for j in range(len(RULES))])
    n=len(rows)
    age=np.full(n,100)
    root=rows[:,1]
    slot=root%10
    length=np.ones((n,2),dtype=int)*4
    unsafe=np.ones_like(length,dtype=bool)
    unsafe[rows[:,0]==0,1]=False
    length[rows[:,0]==3]*=2
    data=describe(rows,root,slot,age,length,unsafe,np.zeros_like(unsafe),draws=200)
    assert data['arms']['equal']['safety']['count']==192
    assert data['arms']['equal']['within5']['count']==0
    assert data['arms']['linear_budget']['safety_mass_of_added_replays']['effective_count']==96
    for key,k in [('by_time',12),('by_slot',10)]:
        assert data[key]['clusters']==k
        v=data[key]['ratios']['equal_over_uniform']
        assert v['safety_per_rollout']['interval']==[2.,2.]
        assert v['safety_per_step']['interval']==[1.,1.]
        assert v['within5_per_step']['interval']==[0.,0.]
    no=compare(np.zeros((51,len(RULES),4)))['wide_over_uniform']['safety_per_step']
    assert no==dict(ratio=None,interval=None,empty_draws=50)
    start=torch.tensor([[0,0],[8,8]])
    z=dict(ticks=16,flags=torch.zeros(2,2,6,dtype=torch.bool),length=torch.full((2,2),8),
           start=start,lane=torch.tensor([[2,1],[2,1]]),spread=torch.ones(2),error=torch.zeros(2,2))
    z['flags'][:,:,4]=True
    z['flags'][0,0,2]=True
    z['flags'][1,1,4:]=torch.tensor([False,True])
    age=torch.tensor([30,342])
    length,bad,timeout=check_replay(z,age)
    assert bad.tolist()==[[True,False],[False,False]] and timeout.sum()==1
    for field,value in [('flags',torch.ones_like(z['flags'])),('length',z['length']+1),
                        ('spread',torch.zeros(2)),('error',torch.full((2,2),1e-3)),
                        ('start',torch.zeros_like(start)),('lane',torch.zeros_like(start))]:
        try:
            check_replay({**z,field:value},age)
        except AssertionError:
            pass
        else:
            raise AssertionError(field)
    print('DRIFT_REPORT_OK')


if __name__=='__main__':
    run()
