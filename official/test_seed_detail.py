"""Separate outcome shifts, repeated slots, opposite changes and raw failure yield."""
from copy import deepcopy
import numpy as np
from seed_score import effects
from seed_detail import training,evidence,ARMS
from test_seed_selection import reject


if __name__=='__main__':
    slots=np.tile((np.arange(4096)//3)[None,None,:],(5,5,1))
    panel={k:(np.zeros_like(slots),np.full_like(slots,60)) for k in ARMS}
    for arm,idx,y,t in [('c1',0,1,75),('m1',1,2,375),('c1',2,2,375),
                        ('m1',3,0,150),('c2',0,2,375),('c2',1,1,120),('m2',2,2,375),
                        ('m2',4,1,80),('c2',4,2,375)]:
        panel[arm][0][0,0,idx]=y
        panel[arm][1][0,0,idx]=t
    primary=effects({k:y==0 for k,(y,_) in panel.items()},slots,reps=100)
    e=evidence(panel,slots,primary,100)
    assert e['lane_signs']['clean']==[[0,0,1],[0,102397,0],[1,0,1]]
    assert e['transition'][1][2][1]==1
    assert e['delta']['clean']['per_pair']==[1,1]
    assert e['delta']['safety']['per_pair']==[-1,0]
    assert e['delta']['timeout']['per_pair']==[0,-1]
    assert e['delta']['by100']['per_pair']==[0,1]
    bad=deepcopy(primary)
    bad['passed']=not bad['passed']
    reject(lambda:evidence(panel,slots,bad,100))
    bad=deepcopy(panel)
    bad['m2'][1][0,0,2]=350
    reject(lambda:evidence(bad,slots,primary,100))
    r=dict(solver_faults=0,entropy=0,updates=1000,prefix_copies=200,failure_root_ess=1098.,
           total=dict(steps=262144000,done=4555000,failed=80000,safety=60000,timeout=20000,
                      failed_per_10k=80000/26214.4))
    assert training(r)['raw_failure']==80000
    r['total']['steps']-=1
    reject(lambda:training(r))
    print('SEED_DETAIL_OK')
