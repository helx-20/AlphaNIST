"""Check the complete cohort cutoff, fresh competition and inclusive failure leads."""
import numpy as np
from drift_hits import count,opportunities


def run():
    x=np.zeros((50,5,6),dtype=int)
    task=np.broadcast_to(np.arange(5),(50,5))
    # First eligible tick 2. Last eligible tick 10. Horizon 40.
    spans=([2,1,8,39],[10,40],[2,39,9],[2,39,9],[11,39])
    for j,durations in enumerate(spans):
        start=0
        for seq,n in enumerate(durations):
            end=start+n
            x[start:end,j,0]=5*seq+j
            x[start:end,j,1]=j
            x[start:end,j,2]=np.arange(n)
            x[end-1,j,3:]=(1,1,1)
            start=end
    x[49,1,5]=0
    a=np.zeros_like(x[:,:,0])
    b=a.copy()
    a[1,0]=1                   # previous episode on the same lane
    a[3+8-6,0]=1               # six actions from termination
    a[2+39-32,2]=1
    a[2+39-33,3]=1
    b[3+8-5,0]=3
    b[10+40-1,1]=1             # full-horizon timeout of the very last start
    b[2+39-2:2+39,2]=1         # two visits to one start
    b[49,4]=1                  # outside the cohort
    v=count(x,task,dict(rank=a,score_issued=b),2,40)
    assert v['episodes']==5 and v['actions']==127 and v['safety_on_first']['count']==1
    assert v['base']['safety']['count']==4 and v['base']['timeout']['count']==1
    r=v['rules']['rank']
    assert r['selected']==3 and r['within32']['safety']['count']==2
    assert r['within5']['safety']['count']==0
    s=v['rules']['score_issued']
    assert s['source_frames']==4 and s['copies']==6 and s['selected']==3
    assert s['within5']['safety']['count']==2 and s['within5']['timeout']['count']==1
    assert v['safety_overlap']['within32']['both']['count']==2
    # A lane outside the cohort can occupy a scarce copy slot. All ties favor lower lanes.
    task=np.zeros((9,102),dtype=int)
    age=np.ones_like(task)
    age[:,100:]=0
    score=np.full(age.shape,.45)
    score[:,100:]=1.
    z=opportunities(task,age,score,[.2],0,8)
    assert z['rank'][:,0].tolist()==[1,0,0,0,0,0,0,0,1]
    assert z['score_request'].sum()==900 and z['score_issued'].sum()==9
    assert np.all(z['score_issued'][:,0]==1)
    print('DRIFT_HITS_OK')


if __name__=='__main__':
    run()
