"""The two split runs share a 54k parent, then diverge even before the first update."""
import numpy as np

from start_series import timeline,SHAS,FIRST,ARMS,AGES
from test_seed_selection import reject


if __name__=='__main__':
    sl=np.tile((np.arange(40)//2)[None,None,:],(5,5,1))
    y=np.zeros_like(sl)
    panel={k:np.stack((y,y+80)) for k in [*SHAS,*[a+str(t) for a in ARMS for t in AGES]]}
    panel['base53'][:,0,0,1]=[1,70]
    panel['split54'][:,1,2,1]=[2,375]
    panel['fresh55'][:,0,4,0]=[1,87]
    panel['fresh59'][:,4,4,1]=[2,375]
    panel['fresh59'][:,4,4,0]=[2,375]
    panel['adaptive59'][1]+=31
    v=timeline(panel,sl,reps=100)
    assert FIRST['fresh']==FIRST['fixed']=='split54'
    assert v['common']['n']==995 and v['common']['mean_steps']['adaptive59']==111.
    assert sum(v['counts']['adaptive59']['by100'])==0
    assert sum(v['counts']['adaptive59']['clean'])==1000
    d=v['clean_changes']
    assert len(d)==3+2*4*3
    assert d['fresh55_minus_split54']['net']==0 and d['fixed55_minus_split54']['net']==1
    assert d['fresh59_minus_base53']['net']==-1 and d['fresh59_minus_fresh57']['net']==-2
    assert d['fresh59_minus_base53']['by_task']==[1,0,0,0,-2]
    assert d['fresh59_minus_base53']['transition']==[[997,0,2],[1,0,0],[0,0,0]]
    reject(lambda:timeline(panel,sl[:4],reps=100))
    reject(lambda:timeline({**panel,'invented54':panel['base53']},sl,reps=100))
    panel['fresh59'][1,4,4,0]=374
    reject(lambda:timeline(panel,sl,reps=100))
    print('START_SERIES_OK')
