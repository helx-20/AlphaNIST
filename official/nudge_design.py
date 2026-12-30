"""Design only. Perturb a COPY of the hand pose before first actuation.
No simulation, training, resampling or edits of the original banks.
"""
from pathlib import Path
import sys,json,hashlib
import torch
import numpy as np
from case_train_check import read,describe,BANK
from case_original import collect,SEEDS
from case_pads import geometry,gripper,solve,screen,USD,Usd,Rotation,digest
from case_lift import SUMMARY,BASE,draw,LANES,BLOCK

SEED=120443
REPS=8
VAR=[('save',0.)]+[(axis,sign*h) for h in (.25,.5,1.,2.,3.,4.)
                     for axis in ('z','y','x') for sign in ((1,) if axis=='z' else (1,-1))]+[('again',0.)]
TARGET=('R02','R06','R08')
TRAIN=('T01','T06','T07','T10','T11','T12','T15','T16','T17','V03')


def limits(path):
    stage=Usd.Stage.Open(str(path))
    joints={p.GetName():p for p in Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies())}
    keys=['panda_joint'+str(i+1) for i in range(7)]
    return np.deg2rad([[joints[k].GetAttribute('physics:'+kind+'Limit').Get()
                        for k in keys] for kind in ('lower','upper')])


def delta(x,r,y,w):
    # Position in mm. Rotation log relative to the current frame in world coordinates.
    v=Rotation.from_matrix(w@r.swapaxes(-2,-1)).as_rotvec()
    return np.column_stack([y-x,100*v])


def transport(state,disp,u,lim):
    """Hold world orientation fixed, use the minimum joint increment at each iteration."""
    s=state.astype(float)
    hx,hr,_=solve(s,u)
    target=hx+disp
    assert disp.shape==hx.shape
    if np.any(disp):
        for i in range(6):
            x,r,_=solve(s,u)
            moment=delta(x,r,target,hr)
            if np.abs(moment).max()<1e-8:
                break
            step=1.e-6
            panel=np.repeat(s,7,axis=0)
            panel[:,13:20]+=np.tile(np.eye(7)*step,(len(s),1))
            y,w,_=solve(panel,u)
            jac=delta(x.repeat(7,0),r.repeat(7,0),y,w).reshape(-1,7,6).transpose(0,2,1)/step
            dq=(np.linalg.pinv(jac,rcond=1.e-9)@moment[:,:,None])[:,:,0]
            assert np.max(np.abs(dq))<.05
            s[:,13:20]+=dq
    out=s.astype(state.dtype)
    assert np.array_equal(out[:,:13],state[:,:13]) and np.array_equal(out[:,20:],state[:,20:])
    assert np.all(out[:,13:20]>=lim[0]) and np.all(out[:,13:20]<=lim[1])
    err=delta(*solve(out,u)[:2],target,hr)
    pos=np.linalg.norm(err[:,:3],axis=1)
    angle=np.linalg.norm(err[:,3:],axis=1)/100
    assert pos.max()<.001 and angle.max()<2.e-6
    return out,pos,angle


def cases(root,u):
    data,cert,bank=read(root,'formal','b')
    assert describe(data,cert,'formal')==json.loads((BASE/'caseMech119formal.json').read_bytes())
    y=np.stack([x['y'] for x in data],1)
    f=y[:,:,2].any(1)
    v=y[:,:,1].any(1)&~f
    tf,sv=np.flatnonzero(f),np.flatnonzero(v)
    assert len(tf)==18 and len(sv)==4
    names=['T%02d'%(i+1) for i in range(18)]+['V%02d'%(i+1) for i in range(4)]
    states=list(bank['state'][np.r_[tf,sv]].numpy())
    cells=list(bank['cells'][np.r_[tf,sv]].numpy())
    z,_=collect(root)
    g=z['slotid'].ravel()
    a=z['a'].reshape(-1,14)
    ids=np.setdiff1d(np.unique(g),np.unique(g[(a==0).any(1)]))
    assert len(ids)==13
    assert digest(BASE/'sevenScaleCheck97.json')==SUMMARY
    proofs=json.loads((BASE/'sevenScaleCheck97.json').read_bytes())['records']
    for name in TARGET:
        j,k=divmod(int(ids[int(name[1:])-1]),8192)
        seed=SEEDS[j]
        file=root/'fiveBanks'/str(seed)/'bank.pt'
        assert seed==proofs[j]['seed'] and digest(file)==proofs[j]['bank']
        b=torch.load(file,map_location='cpu',weights_only=True)
        assert b['info']==bank['info']
        states.append(b['state'][k].numpy())
        cells.append(int(b['cells'][k]))
        names.append(name)
    s=np.asarray(states)
    c=np.asarray(cells,np.int64)
    assert len(s)==len(c)==len(names)==25 and np.all(c[-3:]%5==0)
    # One comparison per case: same task and reset tag, no first-step safety flags
    # in the earlier four null-action probes. Match initial grasp error and finger width.
    goal=np.column_stack([gripper(s,c%5,u)[0],s[:,20]*1000])
    sc=bank['cells'].numpy()
    base=bank['state'].numpy()
    near=np.zeros((len(sc),4))
    for b in range(0,len(sc),8192):
        ix=slice(b,b+8192)
        near[ix,:3]=gripper(base[ix],sc[ix]%5,u)[0]
    near[:,3]=base[:,20]*1000
    ok=~y[:,:,1:4].any((1,2))
    matched=[]
    for k,cc in enumerate(c):
        can=np.flatnonzero((sc==cc)&ok)
        err=np.linalg.norm(near[can]-goal[k],axis=1)
        i=can[err.argmin()]
        assert err.min()>0 and ok[i]
        matched.append(i)
        ok[i]=False
    assert len(set(matched))==len(names)
    assert np.array_equal(sc[matched],c)
    names+=['C'+n for n in names]
    return bank,names,np.vstack([s,base[matched]]),np.tile(c,2),cert


def design(root,lab):
    ge=geometry(lab)
    u=ge[0]
    bank,names,s,c,cert=cases(root,u)
    _,hr,_=solve(s,u)
    lim=limits(lab/USD)
    moved=[]
    for axis,h in VAR:
        direction=hr[:,:,int(axis=='y')] if axis in ('x','y') else np.array([0.,0.,1.])
        moved.append(transport(s,np.broadcast_to(direction*h,(len(c),3)),u,lim))
    states,pos,angle=map(np.stack,zip(*moved))
    assert np.array_equal(states[0],s) and np.array_equal(states[-1],s)
    depth=screen(states.reshape(-1,72),np.tile(c,len(VAR)),ge).reshape(len(VAR),len(c),2,2)
    rng=np.random.default_rng(SEED)
    lane=[]
    for t in range(5):
        ix=np.flatnonzero(c%5==t)
        choices=rng.permutation(BLOCK)+t*BLOCK
        for r,i in enumerate(ix):
            for j in choices[REPS*r:REPS*(r+1)]:
                lane.append((i,j))
    assert len(lane)==REPS*len(c)
    ix,k=np.array(lane).T
    assert np.array_equal(np.bincount(ix),np.full(len(c),REPS))
    assert len(np.unique(k))==len(k) and np.array_equal(k//BLOCK,c[ix]%5)
    pad=draw(bank['cells'],SEED)
    assert len(pad)==LANES and np.array_equal(bank['cells'][pad].numpy()%5,np.arange(LANES)//BLOCK)
    cv=torch.from_numpy
    return dict(names=names,variants=VAR,states=cv(states),cells=cv(c),pos=cv(pos),angle=cv(angle),
                depth=cv(depth),pad=cv(pad),ix=cv(ix),lane=cv(k),bank=BANK,probes=cert,proof=SUMMARY,
                designer=digest(Path(__file__)))


if __name__=='__main__':
    root,lab,name=map(Path,sys.argv[1:])
    assert name.parent==root/'case120nudge' and name.suffix=='.pt'
    d=design(root,lab)
    name.parent.mkdir(exist_ok=True)
    with name.open('xb') as f:
        torch.save(d,f)
    print('DESIGN',digest(name),d['states'].shape,d['pos'].max().item(),d['angle'].max().item())
