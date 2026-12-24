"""Read only complete entropy-on blocks, with the same five-bank records as open_trend."""
from pathlib import Path
import sys,json
import numpy as np
from open_trend import N,STAMP,TASKS,SNAP,file,identity,collect_one,draw_by_task
from open_segments import FIRST,METHODS,groups,stats


def run(root,last):
    end=dict(zip(METHODS,last,strict=True))
    groups(end)
    proof,h=file('trainingHistory72')
    assert h==SNAP and proof['manifest']==STAMP
    ref,_=file('openTrend')
    assert ref['manifest']==STAMP and tuple(ref['tasks'])==TASKS and ref['trials']==N
    slots=None
    inputs={'trainingHistory72':h}
    points={}
    arr=[]
    for m in METHODS:
        idx={row['age']//1000:ref['points'][row['i']] for row in ref['series'][m]}
        assert max(idx)>=end[m]
        points[m]=[]
        for a in range(FIRST,end[m]+1):
            _,key,k=identity(m,a)
            assert idx[a]['key']==key and k<a and idx[k]['age']==k*1000
            point,y,z=collect_one(root,m,a,idx[k]['sha'],proof['alignment'],inputs,None)
            assert point==idx[a]
            if slots is None:
                slots=z
            assert np.array_equal(slots,z)
            points[m].append(point)
            arr.append(y==0)
    assert all(v==ref['inputs'][k] for k,v in inputs.items())
    assert len(set(p['sha'] for rows in points.values() for p in rows))==len(arr)
    join=np.stack(arr,-1)
    samples=draw_by_task(join.astype(np.int8),slots,5000)
    point=join.mean((0,2))*100
    n=end['plain']-FIRST+1
    b=dict(zip(METHODS,np.split(samples,[n],axis=-1),strict=True))
    p=dict(zip(METHODS,np.split(point,[n],axis=-1),strict=True))
    result=stats(p,b,end)
    for row in result['results']:
        m,e,k=row['method'],row['end'],row['kind']
        if k in ('phase','bridge') and m in METHODS:
            c=ref['contrasts'][f"{m}.{e-4*(k=='bridge')}.blocks"]
            assert abs(4*row['value']-c['pp'])<1.e-12
            np.testing.assert_allclose(np.asarray(row['single'])*4,c['single'],atol=1.e-11,rtol=0)
        if k=='mean' and m in METHODS:
            left=e-FIRST-7
            q=points[m][left:left+8]
            assert len(q)==8 and abs(sum(t['success'] for t in q)/(8*1024)-row['value'])<1.e-10
    return dict(manifest=STAMP,inputs=inputs,points=points,tasks=TASKS,bootstrap=5000,
                slots=37530,trials=N,ends=end,**result)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),list(map(int,sys.argv[2:]))),allow_nan=False,indent=2))
