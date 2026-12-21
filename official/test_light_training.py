"""An identical slot can recur across fresh resets, ranks and segments."""
import copy
import json
import numpy as np
from light_training import aggregate,pair,STEPS,TWELFTHS,BUCKET,START


def rejected(fn):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError('accepted mismatched runs')


def segment(offset):
    n=2000 if offset else 6000
    total=dict(steps=n*STEPS,done=100*n,failed=n//500,safety=n//1000,timeout=n//1000)
    b=np.zeros((4,5,4),dtype=np.int64)
    b[2,0]=[total[k] for k in ('steps','done','failed','safety')]
    pieces=[dict(end=offset+j,steps=STEPS*1000,done=100000,failed=2,safety=1,timeout=1,simultaneous=0)
            for j in range(1000,n+1,1000)]
    stats={}
    for k in ['any','safety','timeout']:
        value=total['failed' if k=='any' else k]
        stats[k]=dict(events=value,roots=value,mass=value,root_sq=value,leaf_sq=value)
    a=dict(arm='control',total=total,updates=n,ranks=[dict(bank=str(j),material='m',initial='i',seed=j+66)
          for j in range(2)],intervals=pieces,fields=list(BUCKET),twelfths=list(TWELFTHS),
          bucket=b.tolist(),simultaneous=0,coefficients=stats,solver_faults=0,initial_lr=.001,
          model=dict(sha='a',observations=8388739072+(n+offset)*STEPS),start='a0' if offset else START)
    rows=[np.array([[j,j,5,rank,1.,1.,1.] for j in range(n//1000)],float) for rank in (0,1)]
    return a,rows


def test():
    a,x=segment(0)
    b,y=segment(6000)
    d=aggregate([a,b],[x,y])
    json.dumps(d,allow_nan=False)
    assert d['updates']==8000 and d['total']['failed']==16
    assert d['weighted']['safety']==8 and d['weighted']['completed']==800000
    assert d['coefficients']['any']['roots']==16
    assert d['coefficients']['any']['slot_ess']==2
    assert d['coefficients']['safety']['slot_ess']==1
    assert d['coefficients']['timeout']['root_ess']==8
    assert all(np.all(p[:,2]==5) for p in x+y)
    wrong=copy.deepcopy(b)
    wrong['ranks'][1]['bank']='z'
    rejected(lambda:aggregate([a,wrong],[x,y]))
    wrong=copy.deepcopy(b)
    wrong['intervals'][0]['end']=1000
    rejected(lambda:aggregate([a,wrong],[x,y]))
    for base,offset in [(a,0),(b,6000)]:
        t=copy.deepcopy(base)
        t.update(arm='tree')
        t['model']['sha']='b'
        for rank in t['ranks']:
            rank['forks']={}
        if offset:
            t.update(start='b0',initial_lr=.002)
        pair(base,t,offset)
        t['ranks'][0]['initial']='other'
        rejected(lambda:pair(base,t,offset))
    print('LIGHT_TRAINING_OK')


if __name__=='__main__':
    test()
