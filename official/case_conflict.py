"""Positive witnesses of part-to-fixture overlap, independent of the reset sampler and policy.

A witness proves local overlap of the two saved collision meshes. Lack of one
does not certify separation. Quantities are in mm, not force predictions.
"""
import json,sys
from pathlib import Path
import numpy as np
import trimesh
from case_pads import geometry,FILES,matrix,digest
from case_train_check import read
import torch
from case_original import SEEDS,collect
from case_card import value
from case_accept_check import fraction

HERE=Path(__file__).resolve().parent


def oriented(body):
    assert body.is_watertight and body.is_volume and len(body.split())==1
    return body


def winding(body,p):
    # Oriented solid angle, independent of the nearest-face or ray test.
    u=body.triangles-p
    r=np.linalg.norm(u,axis=-1)
    assert r.min()>1.e-8
    a,b,c=(u/r[:,:,None]).transpose(1,0,2)
    det=(np.cross(a,b)*c).sum(1)
    den=1+((a*b)+(b*c)+(c*a)).sum(1)
    return float(np.arctan2(det,den).sum()/(2*np.pi))


def prove(target,points):
    distance,near,face=trimesh.proximity.closest_point_naive(target,points[None])
    depth=np.linalg.norm(distance[0]-points)
    assert abs(depth-near[0])<1e-8
    w=winding(target,points)
    assert abs(w-1.)<1.e-6
    return distance[0],float(depth),w


def search(source,target):
    # Search only actual surface sites (vertices and triangle centroids).
    query=np.vstack([source.vertices,source.triangles_center])
    keep=np.all((query>target.bounds[0])&(query<target.bounds[1]),1)
    pts=query[keep]
    if len(pts)==0:
        return None
    d=trimesh.proximity.signed_distance(target,pts)
    assert np.all(np.isfinite(d))
    if d.max()<=.001:
        return None
    p=pts[d.argmax()]
    near,v,w=prove(target,p)
    assert abs(v-d.max())<1.e-6
    assert trimesh.proximity.closest_point_naive(source,p[None])[1][0]<1.e-7
    # A ball of radius v around p lies inside the target. An inscribed cube
    # gives a conservative area certificate without approximating a curved patch.
    region=[]
    for thresh in (0.,.5):
        box=(v-thresh-1.e-6)/np.sqrt(3)
        region.append(fraction(source.triangles-p,np.full(3,box),0.) if box>0 else 0.)
    assert 0<=region[1]<=region[0]+1.e-8 and region[0]>0
    return dict(depth=v,winding=w,found=[int((d>u).sum()) for u in (0.,.5)],
                region=region,sites=len(query),p=p,near=near)


def parts(s,ge):
    result=[]
    for j,name in zip((59,45),FILES[0],strict=True):
        ob=ge[1][name].copy()
        ob.vertices=ob.vertices@matrix(s[None,j+3:j+7].astype(float))[0].T+s[j:j+3].astype(float)*1000
        result.append(oriented(ob))
    return result


def audit(s,ge):
    a,b=parts(s,ge)
    return dict(gear_in_base=search(a,b),base_in_gear=search(b,a),
        z_gap=float(a.bounds[0,2]-b.bounds[1,2]),
        v0=[float(np.linalg.norm(s[j:j+3])) for j in [52,55,66,69]])


def pick(root):
    history,proof,b=read(root,'formal','b')
    hit=np.stack([r['y'][:,2] for r in history],1).any(1)
    names={f'T{j+1:02d}':b['state'][i].numpy() for j,i in enumerate(np.flatnonzero(hit))
           if b['cells'][i]%5==0}
    assert len(names)==14 and 'T05' in names
    return names,proof


def run(root,lab):
    torch.set_num_threads(1)
    ge=geometry(lab)
    names,proof=pick(root)
    z,meta=collect(root)
    g=z['slotid']
    rows=np.setdiff1d(np.unique(g),np.unique(g[(z['a']==0).any(-1)]))
    assert len(rows)==13
    for j,num in enumerate(rows):
        bank,i=divmod(int(num),8192)
        b=torch.load(root/'fiveBanks'/str(SEEDS[bank])/'bank.pt',weights_only=True,map_location='cpu')
        if b['cells'][i]%5==0:
            names[f'R{j+1:02d}']=b['state'][i].numpy()
    assert {'R02','R06'}<=names.keys()
    entries={k:audit(s,ge) for k,s in names.items()}
    lift=HERE/'caseLift119.json'
    fields=json.loads(lift.read_bytes())
    assert fields['training']['rows']['T05']['alerts']==[4,4,4]
    return value(dict(history=proof,records=meta,lift=digest(lift),rows=entries))


if __name__=='__main__':
    print(json.dumps(run(*map(Path,sys.argv[1:])),sort_keys=True,allow_nan=False))
