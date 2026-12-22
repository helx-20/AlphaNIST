"""Exercise unequal parent learning rates and shared slots across the restart."""
from copy import deepcopy
import json
import numpy as np

from extension_training import combine,pair
from light_report import STEPS,START,TWELFTHS,BUCKET


def stage(offset,n):
    totals=dict(steps=n*STEPS,done=100*n,failed=n//500,safety=n//1000,timeout=n//1000)
    entries=[dict(end=offset+i,steps=STEPS*1000,done=100000,failed=2,safety=1,timeout=1,simultaneous=0)
             for i in range(1000,n+1,1000)]
    b=np.zeros((4,5,4),np.int64)
    b[2,0]=[totals[k] for k in ('steps','done','failed','safety')]
    data={}
    for k,f in [('any','failed'),('safety','safety'),('timeout','timeout')]:
        v=totals[f]
        data[k]=dict(events=v,roots=v,mass=v,root_sq=v,leaf_sq=v)
    trace=[dict(updates=offset+i,sha=str(offset+i),actions=200*STEPS,over_cap=100)
           for i in range(200,n+1,200)]
    r=dict(name='ordinary',arm='control',entropy=0.,solver_faults=0,ranks=[
            dict(bank=str(i),material='m',initial=str(offset),seed=i+(68 if offset else 66))
            for i in range(2)],total=totals,coefficients=data,simultaneous=0,intervals=entries,
           trace=trace,updates=n,twelfths=list(TWELFTHS),fields=list(BUCKET),over_cap=n//2,
           bucket=b.tolist(),initial_lr=1.e-5,start=str(offset) if offset else START,
           model=dict(sha=str(offset+n),observations=8388739072+(n+offset)*STEPS))
    rows=[np.array([[j,j,17,rank,1.,1.,1.] for j in range(n//1000)],float) for rank in (0,1)]
    return r,rows


def test():
    a,x=stage(0,1000)
    b,y=stage(1000,5000)
    all_rows=combine(a,b,[x,y])
    json.dumps(all_rows,allow_nan=False)
    assert all_rows['over_cap']==3000 and all_rows['total']['steps']==1572864000
    assert all_rows['coefficients']['any']['root_ess']==12
    assert all_rows['coefficients']['any']['slot_ess']==2
    q=deepcopy(b)
    q.update(name='mean',arm='tree',initial_lr=2.e-5,start='other')
    q['model']['sha']='tree'
    for r in q['ranks']:
        r['forks']={}
    pair(b,q,1000)
    for change in ['bank','material','initial','seed','start','steps','trace','over_cap']:
        c=deepcopy(b)
        fn=lambda:combine(a,c,[x,y])
        if change=='seed':
            c['ranks'][1]['seed']=237
            fn=lambda:pair(c,q,1000)
        elif change in ('bank','material'):
            c['ranks'][1][change]='x'
        elif change=='initial':
            c['ranks'][0]['initial']=a['ranks'][0]['initial']
        elif change=='start':
            c['start']='bad'
        elif change=='steps':
            c['intervals'][0]['steps']-=10
        elif change=='trace':
            c['trace'][0]['updates']=200
        else:
            c['over_cap']+=1
        try:
            fn()
        except AssertionError:
            continue
        raise AssertionError(change)


if __name__=='__main__':
    test()
    print('EXTENSION_TRAINING_OK')
