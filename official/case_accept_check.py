"""Check official static acceptance at restored poses and quantify the surface the probes cover."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import torch
from case_accept import LANES,SEEDS,COND,READER,EVAL,digest,lists,INITIAL
from case_pads import geometry,FILES,gripper,pose,matrix,margin,screen
from case_card import value
from case_original import collect
from case_train_check import read

SCAN='0592978f1aa7f3b1112f382bdb57736533e53d3b80748007afa06e111aab10f5'
HERE=Path(__file__).resolve().parent


def clip(poly,normal,d):
    # Keep v . normal <= d. All computations use millimetres.
    if not len(poly):
        return poly
    dist=poly@normal-d
    out=[]
    for i,e in enumerate(dist):
        j=i-1
        if (e<=0)!=(dist[j]<=0):
            out.append(poly[j]+(poly[i]-poly[j])*(dist[j]/(dist[j]-e)))
        if e<=0:
            out.append(poly[i])
    return np.asarray(out).reshape(-1,3)


def area(poly):
    if len(poly)<3:
        return 0.
    return .5*np.linalg.norm(np.cross(poly[1:-1]-poly[0],poly[2:]-poly[0]),axis=1).sum()


def fraction(triangles,h,depth):
    u=h-depth
    assert min(u)>0
    a=0.
    use=((triangles.min(1)<u)&(triangles.max(1)>-u)).all(1)
    for tri in triangles[use]:
        for normal in np.r_[np.eye(3),-np.eye(3)]:
            tri=clip(tri,normal,np.abs(normal)@u)
            if not len(tri):
                break
        # Faces coincident with the box boundary do not count as deeper.
        if len(tri)>=3 and np.all(np.abs(tri.mean(0))<u):
            a+=area(tri)
    return float(a)


def depth_witness(s,t,ge,sample):
    arms,parts=ge
    _,pads=gripper(s[None],np.array([t]),arms)
    body=parts[FILES[t][0]]
    Q=matrix(s[None,62:66].astype(float))[0]
    c=s[59:62].astype(float)*1000
    f=pose(s,t,ge)
    rows=[]
    for j,(x,R,h) in enumerate(pads):
        v=Q.T@(x[0]-c)
        r=Q.T@R[0]
        tri=(body.triangles-v)@r
        p=(sample[t]-v)@r
        gap=(h-np.abs(p)).min(1)
        maximum=margin(tri,h)
        a=[fraction(tri,h,k) for k in (0.,.5)]
        assert 0<=a[1]<=a[0]+1.e-8<=body.area+1.e-7
        np.testing.assert_allclose(maximum.max(),f['held'][j],atol=1.e-8)
        # The box margin is 1-Lipschitz, so a rounded point can only exceed
        # the mesh optimum by its actual distance to the sampled surface.
        from trimesh.proximity import closest_point_naive
        best=sample[t][gap.argmax()][None]
        residual=float(closest_point_naive(body,best)[1][0])
        assert gap.max()<=maximum.max()+residual+1.e-8
        rows.append(dict(inside=float(gap.max()),exact=f['held'][j],fixed=f['fixed'][j],
                         count=[int((gap>k).sum()) for k in (0.,.5)],mm2=a,residual=residual))
    return dict(surface=body.area,pads=rows)


def surface_check(sample,ge,lab):
    from case_surface import check_cloud,scales
    certified=[]
    from trimesh.proximity import closest_point_naive
    err=[]
    assert sample.shape==(5,256,3) and np.isfinite(sample).all()
    for t,(name,_) in enumerate(FILES):
        b=ge[1][name]
        residual=[closest_point_naive(b,u)[1].max() for u in np.split(sample[t],32)]
        err.append(float(max(residual)))
        slack,cap=check_cloud(b,sample[t],scales(lab,name))
        assert err[-1]<=cap+1.e-9 and slack>0.
        certified.append(dict(slack=slack,box_bound=cap,actual=err[-1]))
    return certified


def verify(root,lab,phase,ver):
    ge=geometry(lab)
    f=root/'case119accept'/(phase+ver+'.pt')
    sha=digest(f)
    label=f'five-accept119{phase}{ver}-8741'
    log=Path(label+'.log')
    lines=log.read_text(errors='replace').splitlines()
    assert lines.count(f'EVAL_VERIFIED {label} 0')==lines.count(f'MECH_FINISH {label} {sha}')==1
    a=torch.load(f,weights_only=True,mmap=True,map_location='cpu')
    assert a['collector']==SCAN and a['phase']==phase and a['eval']==EVAL and a['reader']==READER
    assert a['initial']==list(INITIAL) and a['gates']==list(COND)
    assert len(a['rows'])==(7 if phase=='pilot' else 254)
    assert lines.count(f"MECH_SAVED {phase} {len(a['rows'])} {sha}")==1
    sample=a['sample'].numpy().astype(float)*1000
    assert hashlib.sha256(a['sample'].numpy().tobytes()).hexdigest()=='67814a89825016df806ec4cb0126df12c101b18d7ed6bac775748918c58a00b8'
    surf=surface_check(sample,ge,lab)
    j=0
    out=[]
    logs=[]
    errors=[]
    for k,h,b,plans in lists(root,phase):
        assert a['banks'][k]==h
        s,c=b['state'].numpy(),b['cells'].numpy()
        cells=[]
        for order,i,slot,use in plans:
            r=a['rows'][j]
            j+=1
            assert (r['group'],r['order'],r['index'])==(k,order,i)
            np.testing.assert_array_equal(r['slot'].numpy(),slot)
            np.testing.assert_array_equal(r['used'].numpy(),use)
            y,g,p,q=[r[key].numpy() for key in ('y','gap','start','q')]
            assert y.shape==(LANES,3) and y.dtype==np.bool_ and g.shape==(LANES,2)
            assert p.shape==(LANES,len(INITIAL)) and q.shape==(LANES,9)
            assert all(u.dtype==np.float32 and np.isfinite(u).all() for u in (g,p,q))
            np.testing.assert_array_equal(y[:,:2],g>=np.array([-.0005,-.002],dtype=np.float32))
            np.testing.assert_array_equal(q,s[slot,13:22])
            np.testing.assert_allclose(p[:,10:13],s[slot,59:62],atol=2.e-5,rtol=0.)
            np.testing.assert_allclose(p[:,9],s[slot,20],atol=1.e-7,rtol=0.)
            err=np.abs(gripper(s[slot],c[slot]%5,ge[0])[0]-p[:,6:9]*1000).max()
            assert err<.03
            errors.append(err)
            logs.append(f'GATE_BATCH {k} {order} {i} {int(use.sum())} {(~y[use]).sum(0).tolist()}')
            cells.append(dict(slot=slot[use],ok=y[use],gap=g[use]*1000))
        out.append((s,c,{key:np.concatenate([v[key] for v in cells]) for key in cells[0]}))
    assert j==len(a['rows']) and len(a['banks'])==6
    assert sorted(logs)==sorted(t for t in lines if t.startswith('GATE_BATCH '))
    return dict(source=sha,log=digest(log),scan=SCAN,phase=phase,banks=a['banks'],length=j,
                gap=max(errors),sample=hashlib.sha256(a['sample'].numpy().tobytes()).hexdigest(),
                surface_check=surf),ge,out,sample

def trial(sub,ix):
    ids=sub['slot']==ix
    assert ids.any()
    g=sub['gap'][ids]
    return dict(n=int(ids.sum()),rejected=(~sub['ok'][ids]).sum(0),low=g.min(0),high=g.max(0))


def totals(sub):
    slot=sub['slot']
    ok=sub['ok']
    return dict(n=len(slot),slots=len(np.unique(slot)),rejected=(~ok).sum(0),
       any_rejected=len(np.unique(slot[~ok.all(1)])),rejected_slots=[len(np.unique(slot[~col])) for col in ok.T])


def report(root,lab,phase,ver):
    cert,ge,data,cloud=verify(root,lab,phase,ver)
    result=dict(proof=cert,groups=[totals(sub) for s,c,sub in data])
    if phase=='pilot':
        return value(result)
    s,c,sub=data[0]
    np.testing.assert_array_equal(np.sort(sub['slot']),np.arange(len(c)).repeat(2))
    old,prior,b=read(root,'formal','b')
    assert digest(root/'target20'/'pool62'/'shared.pt')==cert['banks'][0]
    np.testing.assert_array_equal(s,b['state'].numpy())
    ref=json.loads((HERE/'casePads119.json').read_bytes())
    hit=np.stack([row['y'][:,2] for row in old],1).sum(1)
    report={}
    for j,i in enumerate(np.flatnonzero(hit)):
        key=f'T{j+1:02d}'
        d=depth_witness(s[i],c[i]%5,ge,cloud)
        np.testing.assert_allclose([r['exact'] for r in d['pads']],ref['training']['rows'][key]['held'])
        report[key]=dict(**trial(sub,i),**d,first=hit[i])
    assert len(report)==18
    result.update(mechanical=prior,train=report)
    z,proof=collect(root)
    g=z['slotid']
    a=z['a']
    rows=np.setdiff1d(np.unique(g),np.unique(g[(a==0).any(-1)]))
    assert len(rows)==13
    cases={}
    for j,(s,c,sub) in enumerate(data[1:]):
        np.testing.assert_array_equal(sub['slot'],z['slot'][j].ravel())
        for h,code in enumerate(rows):
            k,u=divmod(int(code),8192)
            if k==j:
                cases['R%02d'%(h+1)]=dict(**trial(sub,u),**depth_witness(s[u],c[u]%5,ge,cloud))
    assert len(cases)==13
    result.update(episodes=proof,eval=cases,screen=digest(HERE/'casePads119.json'))
    return value(result)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(report(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:]),
                     sort_keys=True,allow_nan=False))
