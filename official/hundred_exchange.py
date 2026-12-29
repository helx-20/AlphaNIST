"""Same-trial transitions among success, early/late unsafe, and timeout; descriptive only."""
import sys,json
from pathlib import Path
import numpy as np
from hundred_timing import CODES,WINDOWS,W,at,verify,files,digest,check_slots,read

LABELS=['success','unsafe_1_32','unsafe_33_375','timeout']
PAIRS=[('P','M'),('M','MR'),('P','MR')]


def triple(p,m,mr):
    assert p.shape==m.shape==mr.shape and p.ndim==3
    ids=np.array([0,1,1,2,3],dtype=np.int32)
    assert all(np.isin(y,np.arange(5)).all() for y in (p,m,mr))
    x=ids[p]*16+ids[m]*4+ids[mr]
    return np.stack([np.bincount(z.ravel(),minlength=64).reshape(4,4,4) for z in x.transpose(1,0,2)])


def analyze(t):
    assert t.shape==(5,4,4,4) and (t>=0).all()
    out={}
    for src,dst in PAIRS:
        k=next(i for i,m in enumerate(CODES) if m not in (src,dst))
        assert CODES.index(src)<CODES.index(dst)
        # Rows indicate the first method, columns the second.
        q=t.sum(k+1)
        flow=q-q.swapaxes(1,2)
        delta=q.sum(1)-q.sum(2)
        np.testing.assert_array_equal(flow.sum(1),delta)
        np.testing.assert_array_equal(flow[:,1,2]+flow[:,0,2]+flow[:,3,2],delta[:,2])
        np.testing.assert_array_equal(-flow[:,1,2]+flow[:,0,1]+flow[:,3,1],delta[:,1])
        out[src+'_'+dst]=dict(table=q.sum(0).tolist(),by_task=q.tolist(),change=delta.sum(0).tolist())
    np.testing.assert_array_equal(np.add(out['P_M']['change'],out['M_MR']['change']),out['P_MR']['change'])
    return out


def run(root,end):
    ref=Path(f'hundredTiming{end}.json')
    base=read(ref)
    assert base['end']==end
    z={}
    for w in W[end]:
        cubes=[]
        for a in WINDOWS[w]:
            name=f'hundredPoint{a}.json'
            raw=read(Path(name),base['inputs'][name])
            verify(raw)
            assert raw['at']==1000*a and raw['order'][1:]==[at(a,m)[0] for m in CODES]
            data=[]
            for key in raw['order'][1:]:
                y,ix=files(root,raw,key)
                check_slots(ix)
                assert (y==0).sum()==raw['totals'][key]['success']
                data.append(y)
            cube=triple(*data)
            assert (cube.sum((1,2,3))==20480).all()
            cubes.append(cube)
        t=sum(cubes)
        for i,code in enumerate(CODES):
            v=t.sum(tuple(k for k in [1,2,3] if k!=i+1))
            n=np.array(base['per_task_counts'][code+'_'+w])
            np.testing.assert_array_equal(v[:,1:],n[:,:3])
            np.testing.assert_array_equal(v[:,0]+n[:,3],np.full(5,81920))
        z[w]=dict(points=WINDOWS[w],cubes=[v.tolist() for v in cubes],pairs=analyze(t))
    return dict(end=end,inputs={ref.name:digest(ref)},labels=LABELS,order=CODES,windows=z)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),separators=(',',':'),allow_nan=False))
