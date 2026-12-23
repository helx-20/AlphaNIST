"""Count each observed action once, through the first terminal in each lane."""
from copy import deepcopy
from endpoint_clipping import observed
from fixed_five import SEEDS
from test_seed_selection import reject


if __name__=='__main__':
    records=[]
    for j,seed in enumerate(SEEDS,1):
        row=dict(actions=20480*j,over_cap=20480,common_limit_rate=1/j,record='abc',sha='s')
        records.append(dict(seed=seed,models={'a':row}))
    x=observed(records,'a','s')
    assert x['rate']==1/3 and x['actions']==307200 and x['over']==102400
    reject(lambda:observed(records[::-1],'a','s'))
    reject(lambda:observed(records,'a','other'))
    y=deepcopy(records)
    y[0]['models']['a']['common_limit_rate']=0.
    reject(lambda:observed(y,'a','s'))
    y[0]['models']['a'].update(common_limit_rate=2.,over_cap=40960)
    reject(lambda:observed(y,'a','s'))
    print('ENDPOINT_CLIPPING_OK')
