"""Exercise the printed gate and paired evidence with offsetting and concordant pairs."""
from copy import deepcopy

import numpy as np
from seed_score import effects
from seed_detail import ARMS,evidence
from replication_table import pairs,present,signed,points
from test_seed_selection import reject


def example(margin):
    ids=np.broadcast_to(np.arange(4096)//4,(5,5,4096)).copy()
    panel={k:(np.zeros_like(ids),np.full_like(ids,60)) for k in ARMS}
    panel['c1'][0][:,:,:64]=1
    panel['m1'][0][:,:,64:80]=1
    panel['c2'][0][:,:,:32]=1
    panel['m2'][0][:,:,32:32+margin]=1
    e=effects({k:y==0 for k,(y,_) in panel.items()},ids,reps=100)
    d=evidence(panel,ids,e,100)
    d.update(banks=e['seeds'],tasks=e['tasks'],trials_per_pair=ids.size,
             training={k:dict(raw_failure=65000,copies=0,per10k=65000/26214.4) for k in ARMS})
    pairs(e,d,100)
    return e,d


if __name__=='__main__':
    assert signed(148)=='+148' and signed(-2)=='−2'
    e,d=example(32)
    assert e['net']>0 and not e['passed']
    assert e['contrasts']['pooled']['macro']['interval'][0]>0
    assert '首次独立训练，未通过' in present(1,e,d)[0]
    assert '追加复现，未通过' in present(2,e,d)[0]
    assert points(e['contrasts']['pooled']['macro']) in '\n'.join(present(1,e,d))
    for action in (lambda a,b:a.update(passed=True),
                   lambda a,b:a['pairs'][0].update(losses=0),
                   lambda a,b:b['counts']['m1'].update(clean=0),
                   lambda a,b:b['lane_signs']['clean'][1].__setitem__(1,10),
                   lambda a,b:a['leave_one_bank_out_pp'].__setitem__(3,0.)):
        a,b=deepcopy(e),deepcopy(d)
        action(a,b)
        reject(lambda:pairs(a,b,100))
    a,b=example(0)
    assert a['passed'] and '追加复现，通过' in present(2,a,b)[0]
    assert '+2,000' in '\n'.join(present(2,a,b))
    print('REPLICATION_TABLE_OK')
