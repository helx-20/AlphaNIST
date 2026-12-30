"""Use local collision assets and stored states to check the geometry immediately before actuation."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from force_start_pose import matrix
from pxr import Usd,UsdGeom,UsdPhysics
import trimesh,hashlib

FILES=(('gear_large','gear_base'),('rectangular_peg_16mm','rectangular_hole_16mm'),
       ('rectangular_peg_12mm','rectangular_hole_12mm'),('round_peg_8mm','round_hole_8mm'),
       ('rj45_plug','rj45_socket'))
GRASP=np.asarray([[-30.3,0,22],[0,0,35],[0,0,35],[0,0,35],[0,0,38.8]])
USD='Robots/FrankaEmika/franka_panda.usda'


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def mesh(asset):
    stage=Usd.Stage.Open(str(asset))
    calc=UsdGeom.XformCache(Usd.TimeCode.Default())
    parts=[]
    for p in Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies()):
        if not p.HasAPI(UsdPhysics.CollisionAPI):
            continue
        assert p.GetTypeName()=='Mesh' and p.GetAttribute('physics:collisionEnabled').Get()!=False
        transform=np.asarray(calc.GetLocalToWorldTransform(p))
        g=UsdGeom.Mesh(p)
        coords=np.asarray(g.GetPointsAttr().Get(),float)
        pts=(coords@transform[:3,:3]+transform[3,:3])*1000
        lens=np.asarray(g.GetFaceVertexCountsAttr().Get())
        assert set(lens)<={3,4}
        flat=np.asarray(g.GetFaceVertexIndicesAttr().Get())
        f=lens.cumsum()-lens
        tri=flat[f[:,None]+[0,1,2]]
        last=flat[f[lens==4,None]+[0,2,3]]
        faces=np.concatenate([tri,last])
        body=trimesh.Trimesh(vertices=pts,faces=faces,process=True)
        parts.append(body)
    assert len(parts)==1
    return parts[0]


def arm(asset):
    stage=Usd.Stage.Open(str(asset))
    calc=UsdGeom.XformCache(Usd.TimeCode.Default())
    get=lambda p,k:p.GetAttribute(k).Get()
    joint={}
    box={}
    for p in Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies()):
        if p.HasAPI(UsdPhysics.CollisionAPI) and p.GetTypeName()=='Cube':
            m=np.array(calc.GetLocalToWorldTransform(p))@np.linalg.inv(np.array(calc.GetLocalToWorldTransform(p.GetParent())))
            np.testing.assert_allclose(m[:3,:3],np.diag(m.diagonal()[:3]),atol=1e-7)
            box[p.GetParent().GetName()]=(m[3,:3]*1000,m.diagonal()[:3]*get(p,'size')*500)
        if 'Joint' in p.GetTypeName():
            link=p.GetRelationship('physics:body1').GetTargets()[0].name
            vec=np.asarray(get(p,'physics:localPos0'),float)*1000
            q=get(p,'physics:localRot0')
            rot=Rotation.from_quat([*q.GetImaginary(),q.GetReal()]).as_matrix()
            assert np.linalg.norm(get(p,'physics:localPos1'))<1e-6
            assert abs(get(p,'physics:localRot1').GetReal())>0.999999
            joint[link]=(vec,rot,get(p,'physics:axis'))
    assert len(box)==2
    return joint,box


def solve(s,u):
    """Use the authored joint frames and stored q to express finger-pad boxes in world millimetres."""
    assert s.ndim==2 and s.shape[1]==72 and np.all(s[:,0:7]==[0,0,0,0,0,0,1])
    off,box=u
    q=s[:,13:22].astype(float)
    r=np.tile(np.eye(3),(len(q),1,1))
    x=np.zeros((len(q),3))
    for i in range(7):
        pos,rot,axis=off['panda_link'+str(i+1)]
        assert axis=='Z'
        x=x+r@pos
        r=r@rot@Rotation.from_euler('z',q[:,i,None]).as_matrix()
    pos,rot,_=off['panda_hand']
    hx=x+r@pos
    hr=r@rot
    tips=[]
    for k,dir in enumerate(('left','right')):
        name='panda_'+dir+'finger'
        p,f,axis=off[name]
        assert axis=='Y'
        delta,h=box[name]
        ctr=p+f@delta
        v=ctr+q[:,7+k,None]*1000*f[:,1]
        tips.append((hx+np.einsum('nij,nj->ni',hr,v),hr@f,h))
    return hx,hr,tips


def gripper(s,t,u):
    hx,hr,tips=solve(s,u)
    body=matrix(s[:,62:66].astype(float))
    grip=s[:,59:62].astype(float)*1000+np.einsum('nij,nj->ni',body,GRASP[t])
    ee=hx+hr[:,:,2]*107
    return np.einsum('nji,nj->ni',hr,grip-ee)*[-1,1,-1],tips


def accuracy(s,c,d,u):
    y=[]
    for k in range(0,len(s),8192):
        a=slice(k,k+8192)
        p,tips=gripper(s[a],c[a]%5,u)
        y.append(np.abs(p[None]-np.stack([q['start'][a,6:9]*1000 for q in d])).max(2))
    return np.concatenate(y,1)

SEAL={"robot":"eaf27723ba1934d792c6876679eb75491bdff944ad108d4e59734fa07dc65809","gear_large":"3181a9aef9abeb5c762e13e104dcf3774439935b9f799abd77a877c0e9ad8c57","gear_base":"0c4353313c6915838ff442b77307957788310db698f1f592b022fa90f03e0d6d","rectangular_peg_16mm":"5278f4af26c8c6932ed24940f99ab5c757eb654fd6acd56d35ef0e8d3cb8bc39","rectangular_hole_16mm":"31c1546c75b7ea481ccd62810ff99280ffa152a956af23529a740347e790ae26","rectangular_peg_12mm":"d77af295ca86ffb19b27efda836f3e9dd683db1face2488719193aa3109c579b","rectangular_hole_12mm":"32a93937e10c8a56cbc53df59fbd3a3dcabae22f1818c6e0889c9fdda9b28e74","round_peg_8mm":"3ed928d899ab416336f1fa17b3ed93e54ef446394fe289c260b9b30f002da3d4","round_hole_8mm":"9c1cfc7f0de6c92a49c9f8d9953bd5a0e73106aafad6e5f8a2d5bb7b1d6e3d79","rj45_plug":"e4574602f8dddaf157f374c58a1b2c2770bf504f177a8889ea3bc41aec944688","rj45_socket":"936c021b7fc29514d1bf92abd9f301bd365769088bacaaebcb440be4aba1dc04"}


def geometry(lab):
    rob=lab/USD
    assert digest(rob)==SEAL['robot']
    bodies={}
    for f in sum(FILES,()):
        p=lab/'Factory'/'NIST'/(f+'.usd')
        assert digest(p)==SEAL[f]
        bodies[f]=mesh(p)
    return arm(rob),bodies


def margin(tris,h):
    """For each triangle, how far can all six walls of the finger pad move inward at once?
    Negative values mean uniform expansion is needed. Resolve each separating axis exactly.
    """
    assert tris.ndim==3 and tris.shape[1:]==(3,3) and h.shape==(3,) and np.all(h>0)
    edge=tris-np.roll(tris,1,axis=1)
    normal=np.cross(edge[:,0],edge[:,1])[:,None,:]
    cross=np.cross(edge[:,:,None,:],np.eye(3)).reshape(-1,9,3)
    axes=np.concatenate([normal,cross],axis=1)
    ua=np.abs(axes)
    norm=ua.sum(2)
    v=np.einsum('nij,nkj->nik',axes,tris)
    tight=ua@h-np.maximum(v.min(2),-v.max(2))
    bounds=np.divide(tight,norm,out=np.full_like(norm,np.inf),where=norm>1e-14)
    basis=h-np.maximum(tris.min(1),-tris.max(1))
    return np.minimum(h.min(),np.minimum(basis.min(1),bounds.min(1)))


def cut(body,x,r,h):
    # x is the pad centre in object coordinates; r maps pad columns to object columns.
    point=(np.asarray(body.vertices)-x)@r
    tr=point[body.faces]
    lo=(h-np.abs(point)).min(1).max()
    cap=(h-np.maximum(tr.min(1),-tr.max(1))).min(1)
    use=cap>lo
    if not use.any():
        return float(lo)
    return float(margin(tr[use],h).max(initial=lo))


def pose(s,t,ge):
    u,parts=ge
    _,tips=gripper(s[None],np.array([t]),u)
    ans={}
    for n,name,j in zip(('held','fixed'),FILES[t],(59,45),strict=True):
        b=parts[name]
        o=s[j:j+3].astype(float)*1000
        r=matrix(s[None,j+3:j+7].astype(float))[0]
        ans[n]=[cut(b,r.T@(x[0]-o),r.T@a[0],h) for x,a,h in tips]
    return ans

def positive(body,x,r,h):
    """Triangle/pad contact depths when positive, zero otherwise. The AABB filter cannot reject overlap."""
    vertices=np.asarray(body.vertices)
    faces=np.asarray(body.faces)
    centre=(vertices.max(0)+vertices.min(0))/2
    radius=np.max(np.linalg.norm(vertices-centre,axis=1))+np.linalg.norm(h)
    tmp=np.zeros(len(x))
    good=np.flatnonzero(np.linalg.norm(x-centre,axis=1)<=radius+1.e-6)
    # Bound temporary memory, independently of the number of cases and target mesh size.
    step=max(2,50000//len(faces))
    for j in range(0,len(good),step):
        a=good[j:j+step]
        loc=(vertices-x[a,None,:])@r[a]
        hit=np.ones((len(a),len(faces)),dtype=bool)
        for axis in range(3):
            v=loc[:,:,axis]
            lo=v<-h[axis]
            hi=v>h[axis]
            i,k,l=faces.T
            hit&=~((lo[:,i]&lo[:,k]&lo[:,l])|(hi[:,i]&hi[:,k]&hi[:,l]))
        rows,cols=np.nonzero(hit)
        if len(cols):
            m=margin(loc[rows[:,None],faces[cols]],h)
            np.maximum.at(tmp,a[rows],m)
    return tmp


def screen(s,c,ge):
    """All initial states, neither labels nor trial results enter."""
    u,parts=ge
    out=np.zeros((len(s),2,2))
    for t,(held,fixed) in enumerate(FILES):
        ids=np.where(c%5==t)[0]
        for j in range(0,len(ids),4096):
            use=ids[j:j+4096]
            a=s[use].astype(float)
            _,tips=gripper(a,c[use]%5,u)
            for ix,(p,offset) in enumerate(((held,59),(fixed,45))):
                o=a[:,offset:offset+3]*1000
                R=matrix(a[:,offset+3:offset+7]).swapaxes(1,2)
                for k,(x,r,h) in enumerate(tips):
                    centres=np.einsum('nij,nj->ni',R,x-o)
                    out[use,ix,k]=positive(parts[p],centres,R@r,h)
    return out
