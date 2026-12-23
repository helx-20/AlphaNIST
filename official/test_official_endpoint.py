"""Check signs, paired drift, wins and interval direction with repeated slots."""
from copy import deepcopy
import numpy as np
from fixed_five import TASKS
from official_endpoint import REFS,analyze,reverse
from refresh_endpoint import compare
from test_seed_selection import reject


def row(d):
    v=d['outcomes']['clean']
    return dict(wins=v['won'],losses=v['lost'],**{k:v[k] for k in (*TASKS,'net','macro','other_four','by_task','by_bank')})


if __name__=='__main__':
    slots=np.tile((np.arange(20)//2)[None,None,:],(5,5,1))
    rng=np.random.default_rng(9321)
    panel={}
    for k in (*REFS,'adaptive59'):
        y=rng.choice([0,1,2],size=slots.shape,p=[.93,.05,.02])
        t=np.where(y==2,375,rng.integers(80,140,slots.shape))
        panel[k]=(y,t)
    d=analyze(panel,slots,reps=100)
    for k,q in d['official_minus'].items():
        opposite=row(compare(panel,slots,'adaptive59',k,100))
        reverse(q,opposite,250)
        bad=deepcopy(opposite)
        bad['by_task'][0]+=1
        reject(lambda:reverse(q,bad,250))
        bad=deepcopy(opposite)
        bad['macro']['interval'].reverse()
        reject(lambda:reverse(q,bad,250))
    panel['adaptive54']=panel['plain54']
    panel['adaptive59']=panel['plain59']
    d=analyze(panel,slots,reps=100)
    for v in d['change_in_gap'].values():
        assert v['net']==0 and v['macro']==dict(pp=0.,interval=[0.,0.])
    print('OFFICIAL_ENDPOINT_OK')
