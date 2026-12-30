"""Compare the stored reset probes with the continuous surface where the gear crosses a pad or post."""
from pathlib import Path
import numpy as np
import json,sys,torch,trimesh
from case_pads import FILES,gripper,matrix,digest
from case_conflict import pick,parts,prove,audit,HERE
from case_accept_check import depth_witness,verify
from case_original import collect
from case_card import value
from case_cut import witness


def coords(s,ge,sample,j):
    body=ge[1][FILES[0][0]]
    _,pads=gripper(s[None],np.array([0]),ge[0])
    x,R,h=pads[j]
    Q=matrix(s[None,62:66].astype(float))[0]
    c=s[59:62].astype(float)*1000
    v=Q.T@(x[0]-c)
    r=Q.T@R[0]
    sites=(sample[0]-v)@r
    tri=(body.triangles-v)@r
    loc,de=witness(body,v,r,h)
    point=(loc-v)@r
    assert abs((h-np.abs(point)).min()-de)<1.e-7
    return sites,tri,h,point


def pair(s,ge,sample,j):
    sites,tri,h,p=coords(s,ge,sample,j)
    gear=ge[1][FILES[0][0]]
    gap=(h-np.abs(sites)).min(1)
    q=sites[gap.argmax()]
    d=depth_witness(s,0,ge,sample)
    row=d['pads'][j]
    assert abs(row['inside']-gap.max())<1.e-8
    assert abs(row['exact']-(h-np.abs(p)).min())<1.e-8
    assert row['count']==[int((gap>t).sum()) for t in (0.,.5)]
    return dict(**row,face=j,sites=256,total_mm2=gear.area,frac=np.array(row['mm2'])/gear.area,
                p=p,q=q,h=h,probe_gap=float(np.linalg.norm(sites-p,axis=1).min()))


def fixture(s,ge,sample):
    a,b=parts(s,ge)
    xy=sample[0]@matrix(s[None,62:66].astype(float))[0].T+s[59:62].astype(float)*1.e3
    d=trimesh.proximity.signed_distance(b,xy)
    assert len(d)==256 and np.isfinite(d).all()
    for k in np.flatnonzero(d>.001):
        _,v,w=prove(b,xy[k])
        assert abs(v-d[k])<1.e-6
    z=audit(s,ge)['gear_in_base']
    assert z is not None
    return dict(exact_lower=z['depth'],inside=float(d.max()),sites=256,mm2_lower=z['region'],
                total_mm2=a.area,probe_gap=float(np.linalg.norm(xy-z['p'],axis=1).min()),
                count=[int((d>t).sum()) for t in (0.,.5)])


def inputs(root,lab):
    proof,ge,data,sample=verify(root,lab,'pilot','a')
    z,meta=collect(root)
    ids=z['slotid']
    rare=np.setdiff1d(np.unique(ids),np.unique(ids[(z['a']==0).any(-1)]))
    assert len(rare)==13
    seen={}
    for case,j in [(2,1),(6,0)]:
        k,i=divmod(int(rare[case-1]),8192)
        s,c,_=data[k+1]
        assert c[i]==5
        seen[case]=(s[i],j)
    names,cert=pick(root)
    return seen,ge,sample,names['T05'],dict(sample=proof['sample'],source=proof['source'],training=cert['data'],records=meta)


def run(root,lab):
    seen,ge,sample,s,proof=inputs(root,lab)
    trials={f'R{k:02d}':pair(u,ge,sample,j) for k,(u,j) in seen.items()}
    trials['T05']=fixture(s,ge,sample)
    return value(dict(proof=proof,rows=trials))


if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(run(*map(Path,sys.argv[1:])),sort_keys=True,allow_nan=False))
