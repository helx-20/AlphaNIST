"""Detect accidental mixing of conditional means, end success, and timeouts."""
from copy import deepcopy
import numpy as np

from long_panel import ARMS,AGES,indicators,comparisons,drift
from test_seed_selection import reject


if __name__=='__main__':
    # Two repetitions per slot. Reuse the slot numbers in different banks.
    slots=np.tile((np.arange(40)//2)[None,None,:],(5,5,1))
    y=np.zeros_like(slots)
    t=y+75
    panel={m+str(i):np.stack((y,t)) for m in ARMS for i in AGES}
    for a in ARMS:
        panel[a+'59'][1]+=50
        panel[a+'59'][:,0,0,0]=[2,375]
    panel['plain59'][:,0,0,1]=[2,375]
    panel['fixed59'][:,1,0,0]=[2,375]
    panel['fresh59'][:,0,1,3]=[1,76]
    panel['fresh55'][:,0,2,0]=[2,375]
    table,z=comparisons(panel,slots,reps=100)
    assert sum(table['plain55']['by100'])==1000 and sum(table['plain59']['by100'])==0
    assert z['plain_drift_clean']['net']==-2 and z['plain_drift_timeout']['net']==2
    assert z['update55_clean']['net']==-1 and z['update59_clean']['net']==0
    assert z['fresh_relative_drift_clean']['net']==1
    assert z['fresh_relative_drift_safety']['net']==1
    assert z['fresh_relative_drift_timeout']['net']==-2
    assert z['fresh_relative_drift_clean']['macro']['pp']==.1
    r=drift(panel,slots)
    assert r['common']==995 and r['arms']['adaptive']['common_mean']==[75.,75.,125.]
    assert r['arms']['fresh']['transition'][0]==[997,1,1]
    assert r['clean_to_timeout']['plain_fixed']==dict(common_lanes=1,union_lanes=3,slots=[1,2],common_slots=1)
    bad=deepcopy(panel)
    bad['plain59'][1,0,0,0]=374
    reject(lambda:comparisons(bad,slots,reps=100))
    reject(lambda:indicators(y+3,t))
    print('LONG_PANEL_OK')
