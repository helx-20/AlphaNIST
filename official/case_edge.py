"""Where does the held root cross? Verify 42 original cases against paired controls without re-labelling."""
from pathlib import Path
import numpy as np,torch,hashlib,json,sys,itertools
from pxr import Usd,UsdGeom,UsdPhysics
from case_pads import geometry,FILES,matrix,pose,digest
from case_card import borders,value,original,SEEDS,collect
from case_check import batches
from case_motion_check import verify,ARMS,MODES

HERE=Path(__file__).resolve().parent


def table(lab):
    """Rigid collision box in the scene, transformed by TABLE_CFG, not an episode boundary."""
    path=lab/'Factory/Mounts/UWPatVention/pat_vention.usd'
    s=Usd.Stage.Open(str(path))
    cache=UsdGeom.XformCache(Usd.TimeCode.Default())
    boxes=[]
    for p in Usd.PrimRange.Stage(s,Usd.TraverseInstanceProxies()):
        if p.HasAPI(UsdPhysics.CollisionAPI):
            assert p.GetTypeName()=='Cube'
            m=np.array(cache.GetLocalToWorldTransform(p))
            v=np.array(list(itertools.product([-1.,1.],repeat=3)))*p.GetAttribute('size').Get()/2
            a=v@m[:3,:3]+m[3,:3]
            xyz=np.column_stack([.4+a[:,1],-a[:,0],a[:,2]-.868])*1000
            if abs(xyz[:,2].max())<.1:
                boxes.append([xyz.min(0),xyz.max(0)])
    assert len(boxes)==1
    lo,hi=boxes[0]
    np.testing.assert_allclose([lo,hi],[[-282.41,-543.26,-66],[1082.41,543.26,0]],atol=.02,rtol=0)
    return dict(low=lo,high=hi,usd=digest(path))


def dims(s,t,ge):
    a=ge[1][FILES[t][0]]
    x=a.vertices@matrix(s[None,62:66].astype(float))[0].T+s[None,59:62].astype(float)*1000
    return dict(lo=x.min(0),hi=x.max(0),radius=np.linalg.norm(a.vertices,axis=1).max(),
                pads=pose(s,t,ge),velocity=s[66:72])


def summarize(x,p,cross,board):
    xyz=x[:,12:15]
    assert len(x)>0 and not borders(p[10:13])
    assert bool(cross)==bool(borders(xyz[-1]))
    assert all(not borders(pos) for pos in xyz[:-1])
    a=np.vstack([p[10:13],xyz]).astype(float)*1000
    b=a[-1]
    delta=a[1:]-a[0]
    xy=delta[:,:2]
    mv=np.linalg.norm(xy,axis=1)
    gap=np.linalg.norm(x[:,8:11].astype(float),axis=1)*1000
    d=float(np.linalg.norm(p[6:9].astype(float))*1000)
    lo,hi=board['low'],board['high']
    margin=np.minimum(b[:2]-lo[:2],hi[:2]-b[:2]).min()
    turn=np.where(mv>1.)[0]
    length=len(a)-1
    return dict(n=length,side=borders(xyz[-1]),first_move=None if not len(turn) else int(turn[0])+1,
                start_gap=d,min_gap=float(gap.min()),peak=float(x[:,7].max()),first=a[1],last=b,
                low_z=float(a[:,2].min()),first_xy=mv[0],table_margin=float(margin),
                path=a[:25].round(4),extra=a[25::8].round(4),last_span=np.ptp(a[-10:],axis=0))


def record(root,lab,ver):
    f=HERE/'caseMotion119.json'
    m=json.loads(f.read_bytes())
    data,cert=verify(root,lab,'formal',ver)
    assert value(cert)==m['proof']
    z,pr=collect(root)
    assert m['evaluation']['proof']==pr
    seen=original(z)
    diag=json.loads((HERE/'caseCount119.json').read_bytes())['detail']
    g=geometry(lab)
    board=table(lab)
    proof=[]
    labels=[mod+'_'+a for mod in MODES for a in ARMS]
    parts={(k,row,m):q for k,_,row,m,sl,uv,q in data if k>0}
    assert len(parts)==80
    rows=[]
    for k,seed in enumerate(SEEDS):
        bank=torch.load(root/'fiveBanks'/str(seed)/'bank.pt',map_location='cpu',weights_only=True)
        s=bank['state'].numpy()
        for i,(old,v,receipt) in enumerate(batches(root,seed,'policy')):
            proof.append(receipt)
            np.testing.assert_array_equal(z['slot'][k,i],old['slots'])
            np.testing.assert_array_equal(z['n'][k,i,:,6],old['length'])
            np.testing.assert_array_equal(z['y'][k,i,:,6],old['outcome'])
            for j in np.flatnonzero(z['a'][k,i,:,6]==2):
                r=seen[k,i,j]
                case=r['number']
                init=s[z['slot'][k,i,j]]
                a=diag[case-1]
                assert (a['number'],a['code'],a['length'],a['step'],a['replay'])==(case,2,r['length'],v['n'][j],v['code'][j])
                pair=dict(pose=dims(init,j//512,g),case=case,rare=r['rare'],task=r['task'],tag=r['tag'],
                          n=r['length'],witness=r['witness'],replay=a['replay'])
                assert not init[66:72].any()
                def one(q,p,flag):
                    np.testing.assert_allclose(p[j,10:13],init[59:62],atol=2.e-5,rtol=0.)
                    return summarize(q['x'][q['b'][j]:q['e'][j]+1],p[j],flag,board)
                pair['policy']=one(v,v['start'],v['y'][j,2])
                for mod in MODES:
                    for arm,q in zip(ARMS,parts[k+1,i,mod],strict=True):
                        pair[mod+'_'+arm]=one(q,q['p'],q['flags'][j,3])
                rows.append(pair)
    expect=json.loads((HERE/'caseReview119.json').read_bytes())
    assert proof==[r for r in expect['proof'] if r['mode']=='policy']
    assert len(rows)==42
    for rare,group in m['evaluation']['rows'].items():
        subset=[r for r in rows if r['rare']==int(rare[1:])]
        assert {r['case'] for r in subset}==set(group['examples'])
        assert [sum(bool(r[v]['side']) for r in subset) for v in labels]==group['stats']['oob']
    return value(dict(table=board,rows=rows,motion=digest(f),review=digest(HERE/'caseReview119.json'),
                 counts=digest(HERE/'caseCount119.json'),modes=labels))


if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(record(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]),sort_keys=True,allow_nan=False))
