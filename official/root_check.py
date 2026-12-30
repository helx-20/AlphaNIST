"""Read back each commanded action, initial geometry and the three safety tests independently."""
import sys,json
from pathlib import Path
import torch
import numpy as np
from root_replay import BASE,EVAL,BANK,GUARD,READER,DESIGN,CONTROL,KEYS,INITIAL,COLS,AUX,LANES,BLOCK
from root_replay import ITEMS,PIN,ROOT,digest,choose
from pose_check import metrics,safety
from case_card import value
from case_pads import geometry,gripper
from guard import limits

SCAN='b1c7d096f9e3dce97f2e3815c24e14fa32d98f4254a2ee997d755df83146d721'
SRC='9d1c51ecc9ebc9ad9e1b5a05375ca9bd1508eabaf886e011c1c72f4315970ca9'


def verify(root,lab,phase,ver,gpu):
    assert phase in ('formal','pilot') and len(ver)==1 and ver.islower() and gpu in ('0','1')
    path=root/'case120switch'
    p=path/'designa.pt'
    assert digest(p)==DESIGN and digest(BASE/'guard.py')==GUARD
    d=torch.load(p,map_location='cpu',weights_only=True)
    assert d['design']==SRC==digest(BASE/'switch_design.py')
    assert digest(BASE/'root_replay.py')==SCAN and digest(BASE/'envelope_replay.py')==CONTROL
    bank=root/'target20'/'pool62'/'shared.pt'
    assert digest(bank)==BANK
    b=torch.load(bank,map_location='cpu',weights_only=True)
    f=root/'case120root'/(phase+ver+'.pt')
    h=digest(f)
    name=f'five-root120{phase}{ver}-8741'
    log=Path(name+'.log')
    lines=log.read_text(errors='replace').splitlines()
    assert lines.count(f'EVAL_VERIFIED {name} {gpu}')==lines.count(f'MECH_FINISH {name} {h}')==1
    a=torch.load(f,weights_only=True,mmap=True,map_location='cpu')
    assert a['collector']==SCAN and a['eval']==EVAL and a['reader']==READER and a['guard']==GUARD
    assert a['control']==CONTROL and a['design']==DESIGN and a['phase']==phase
    assert a['flags']==list(KEYS) and a['initial']==list(INITIAL)
    assert a['cols']==list(COLS) and a['aux']==list(AUX)
    assert lines.count(f"MECH_SAVED {phase} {len(a['rows'])} {h}")==1
    col,treat=choose(phase)
    assert len(a['rows'])==len(col)*len(treat)==(60 if phase=="formal" else 20)
    s,c=[b[term][d['pad']].numpy().copy() for term in ('state','cells')]
    groups,sel,layout=[d[k].numpy() for k in ('groups','active','lanes')]
    kk=layout.flatten()
    j0=groups[:,0].repeat(8)
    assert sel.shape==groups.shape==(20,6) and layout.shape==(20,8)
    np.testing.assert_array_equal(np.sort(groups[sel]),np.arange(64))
    assert len(np.unique(kk))==len(kk)==160
    c[kk]=d['cells'][j0].numpy()
    assert np.array_equal(c%5,np.arange(LANES)//BLOCK)
    ge=geometry(lab)
    start={}
    state=d['states'][0].numpy()
    np.testing.assert_array_equal(state[groups],np.repeat(state[groups[:,:1]],6,axis=1))
    pos=np.array([j+t for j in ROOT for t in range(3)])
    from hashlib import sha256
    def ref(item):
        expected=state[j0].copy()
        for j in ROOT:
            if item in (0,9) or (item==1 and j!=0) or (item==2 and j==0):
                continue
            grid=np.rint(expected[:,j:j+3].astype(float)*131072)
            if item in (4,5):
                grid[:,0]+=(-1 if item==4 else 1)
            if item in (6,7):
                grid[:,1]+=(-1 if item==6 else 1)
            expected[:,j:j+3]=grid/131072
        return expected
    for m in treat:
        s[kk]=ref(m)
        # The authored forward kinematics is relative to the robot base.
        local=s.astype(float)
        xyz=local[:,:3].copy()
        for j in ROOT:
            local[:,j:j+3]-=xyz
        if m in (4,5,6,7):
            np.testing.assert_array_equal(local[kk],ref(3))
        start[m]=gripper(local,c%5,ge[0])[0]
    table=a['base']['geom'].numpy()
    assert table.shape==(LANES,14,3) and sha256(table.tobytes()).hexdigest()==PIN
    np.testing.assert_array_equal(table,np.broadcast_to(table[:1],table.shape))
    origins=a['base']['origins'].numpy()
    assert origins.shape==(160,3) and np.isfinite(origins).all()
    gbase=a['rows'][0]
    calls=[]
    obs=np.full((64,len(ITEMS),8,6),np.nan)
    live=np.full((20,len(ITEMS),8,72),np.nan)
    rel_grip=np.full((20,len(ITEMS),8,3),np.nan)
    subtract=np.repeat(origins[:,None,:],4,axis=1).reshape(160,12)
    for i in col:
        ids=groups[:,i].repeat(8)
        actives=sel[:,i]
        for item in treat:
            r=a['rows'][len(calls)]
            assert (r['index'],r['mode'])==(i,ITEMS[item])
            wd=r['absolute'].numpy()
            y,p,x,q,aux,lim,relative=[r[v].numpy() for v in ('y','start','post','q','aux','limit','relative')]
            assert y.shape==(LANES,6) and y.dtype==np.bool_ and not y[:,[0,5]].any()
            assert aux.shape==(LANES,len(AUX)) and p.shape==(LANES,len(INITIAL))
            assert x.shape==(LANES,len(COLS)) and lim.shape==(LANES,7) and relative.shape==(160,72)
            assert all(v.dtype==np.float32 and np.isfinite(v).all() for v in (p,x,q,aux,lim,relative))
            s[kk]=ref(item)
            assert wd.shape==(160,72) and np.isfinite(wd).all()
            np.testing.assert_array_equal(wd[:,pos]-subtract,relative[:,pos])
            np.testing.assert_allclose(wd[:,pos],s[kk][:,pos]+subtract,atol=1.e-5,rtol=0)
            assert np.array_equal(q,s[:,13:22]) and (lim>0).all()
            act=np.zeros((LANES,8),np.float32)
            act[:,7]=1.
            act[kk]=d['actions'][ids].numpy()
            np.testing.assert_array_equal(aux[:,7:],act)
            assert (np.abs(act[:,:7])<=limits('cpu',.9).numpy()+1.e-5).all()
            np.testing.assert_array_equal(safety(x,metrics(x)),y[:,2:5])
            np.testing.assert_array_equal((np.abs(aux[:,:7])>1).any(1),y[:,1])
            np.testing.assert_array_equal(lim,gbase['limit'].numpy())
            np.testing.assert_allclose(p[:,10:13],s[:,59:62],atol=2.e-5,rtol=0)
            np.testing.assert_allclose(p[:,9],s[:,20:22].mean(1),atol=1.e-7,rtol=0)
            np.testing.assert_allclose(p[:,6:9]*1000,start[item],atol=.03,rtol=0)
            np.testing.assert_array_equal(relative[:,13:31],s[kk,13:31])
            np.testing.assert_array_equal(relative[:,[44,58]],s[kk][:,[44,58]])
            np.testing.assert_allclose(relative[:,pos],s[kk][:,pos],atol=2.e-5,rtol=0)
            v=relative.reshape(20,8,-1)
            g=p[kk,6:9].reshape(20,8,3)
            if i:
                np.testing.assert_array_equal(live[:,item],v)
                np.testing.assert_array_equal(rel_grip[:,item],g)
            live[:,item]=v
            rel_grip[:,item]=g
            fields=np.column_stack([y[:,1:5],x[:,7],np.max(np.abs(aux[:,:7]),axis=1)])
            obs[groups[actives,i],item]=fields[layout[actives]]
            calls.append(f'ROOT_BATCH {i} {ITEMS[item]} {int(actives.sum())} {y[kk].sum(0).tolist()}')
    assert calls==[k for k in lines if k.startswith('ROOT_BATCH ')]
    assert np.isfinite(live).all()
    for i,j in [(0,9),(3,8)]:
        np.testing.assert_array_equal(live[:,i],live[:,j])
    stored=groups[sel & np.isin(np.arange(6),list(col))]
    assert np.isfinite(obs[stored]).all() and len(d['labels'])==64
    reference=np.stack([ref(i).reshape(20,8,72) for i in treat],axis=1)
    np.testing.assert_array_equal(reference[:,:,0:1].repeat(8,axis=2),reference)
    inp=reference[:,:,:,pos].reshape(20,len(ITEMS),8,4,3)
    for j in (4,5,6,7):
        diff=inp[:,j].astype(float)-inp[:,3]
        np.testing.assert_array_equal(diff,np.repeat(diff[:,:,:1,:],4,axis=2))
    # Retain measured differences even if some coordinates are not exactly representable.
    dr=np.abs(live[:,:,:,pos]-reference[:,:,:,pos]).max((2,3))
    cross=np.ptp(live[:,:,:,pos],axis=2).max(2)
    other=np.delete(live,pos,axis=3)
    other_delta=np.ptp(other,axis=2).max(2)
    full=np.ptp(live,axis=2).max(2)
    grip=np.ptp(rel_grip,axis=2).max(2)
    group_ids={int(g):j for j,v in enumerate(groups) for g in v}
    meta=dict(log=digest(log),source=h,guard=GUARD,design=DESIGN,collector=SCAN,phase=phase,batches=len(calls),
              gpu=int(gpu),items=list(ITEMS),commands=len(stored),slots=20,lanes=8,active=len(stored)*len(treat)*8,
              materials=PIN,origins=origins.reshape(20,8,3),distinct=len(np.unique(origins,axis=0)),
              max_abs=float(np.abs(origins).max()),positions_um=cross*1.e6,observed_minus_input_um=dr*1.e6,
              other=other_delta,exact=full==0,grip_um=grip*1.e6,
              row=[group_ids[j] for j in range(64)],order=[d['labels'][u]['key'] for u in groups[:,0]])
    return d['labels'],obs,meta


def recount(m,exact):
    assert m.shape[1:]==(10,8) and exact.shape==m.shape[:2] and m.dtype==np.bool_
    hits=m.sum(2)
    mixed=(hits>0)&(hits<8)
    pair=lambda a,b:dict(flips=(m[:,a]!=m[:,b]).sum(),both=(mixed[:,a]&mixed[:,b]).sum(),
                          single=(mixed[:,a]!=mixed[:,b]).sum(),lines=np.where(mixed[:,a]&mixed[:,b])[0])
    return dict(n=len(m),forces=hits.sum(0),mixed=mixed.sum(0),lines_exact=exact.sum(0),
                mixed_exact=(mixed&exact).sum(0),pairs=len(m)*28,flips=(hits*(8-hits)).sum(0),
                reported=pair(0,9),aligned=pair(3,8),
                changed_from_aligned=(m!=m[:,3:4,:]).sum((0,2)),
                changed_from_native=(m!=m[:,:1,:]).sum((0,2)),
                both_shifted=((m[:,4:8,:]!=m[:,3:4,:]).any(1)).sum())


def report(labels,obs,meta):
    if meta['phase']=='pilot':
        return value(dict(proof=meta))
    assert np.isfinite(obs).all() and obs.shape==(64,10,8,6)
    speed,force,out,ok=np.moveaxis(obs[:,:,:,:4].astype(bool),3,0)
    assert np.array_equal(obs[:,:,:,4]>50,force) and np.array_equal(obs[:,:,:,5]>1,speed)
    code=speed.astype(int)+2*force+4*out+8*ok
    rows=[]
    groups={}
    for i,item in enumerate(labels):
        k='always' if item['witness']==4 else 'varied' if item['first'] else 'same_slot_success'
        assert (item['orig']==1)==item['first']==(k!='same_slot_success')
        groups.setdefault(k,[]).append(i)
        assert meta['order'][meta['row'][i]]==item['key']
        rows.append(dict(key=item['key'],trial=item['case'],kind=k,task=item['task'],code=code[i],force=obs[i,:,:,4]))
    ans={}
    for k,idx in groups.items():
        exact=meta['exact'][np.asarray(meta['row'])[idx]]
        z=recount(force[idx],exact)
        z.update(slots=len(set(labels[i]['key'] for i in idx)))
        ans[k]=z
    assert [ans[k]['n'] for k in ('varied','always','same_slot_success')]==[26,9,29]
    return value(dict(proof=meta,rows=rows,groups=ans))


if __name__=='__main__':
    torch.set_num_threads(2)
    summary=report(*verify(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:6]))
    with Path(sys.argv[6]).open('x') as f:
        json.dump(summary,f,allow_nan=False,sort_keys=True,separators=(',',':'))
        f.write('\n')
    p=summary['proof']
    print(p['phase'],p['distinct'],np.max(p['positions_um'],axis=0).round(3),np.array(p['exact']).sum(0))
    for k,v in summary.get('groups',{}).items():
        print(k,v['mixed'],v['flips'],v['changed_from_aligned'])
