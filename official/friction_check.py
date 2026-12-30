"""Read back each commanded action, initial geometry and the three safety tests independently."""
import sys,json
from pathlib import Path
import torch
import numpy as np
from friction_replay import BASE,EVAL,BANK,GUARD,READER,DESIGN,CONTROL,KEYS,INITIAL,COLS,AUX,LANES,BLOCK
from friction_replay import REFERENCE,ITEMS,PARAMS,ROOT,digest,choose
from pose_check import metrics,safety
from case_card import value
from case_pads import geometry,gripper
from guard import limits

SCAN='bb3b83ce2812c892f5d6714d76ea7a103a685eca0bcf378fa5c1fe43a673af21'
SRC='9d1c51ecc9ebc9ad9e1b5a05375ca9bd1508eabaf886e011c1c72f4315970ca9'


def verify(root,lab,phase,ver,gpu):
    assert phase in ('formal','pilot') and len(ver)==1 and ver.islower() and gpu in ('0','1')
    path=root/'case120switch'
    p=path/'designa.pt'
    assert digest(p)==DESIGN and digest(BASE/'guard.py')==GUARD
    d=torch.load(p,map_location='cpu',weights_only=True)
    assert d['design']==SRC==digest(BASE/'switch_design.py')
    assert digest(BASE/'friction_replay.py')==SCAN and digest(BASE/'envelope_replay.py')==CONTROL
    bank=root/'target20'/'pool62'/'shared.pt'
    assert digest(bank)==BANK
    b=torch.load(bank,map_location='cpu',weights_only=True)
    f=root/'case120friction'/(phase+ver+'.pt')
    h=digest(f)
    name=f'five-friction120{phase}{ver}-8741'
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
    assert len(a['rows'])==len(col)*len(treat)==(132 if phase=="formal" else 20)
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
    for q in [False,True]:
        s[kk]=state[j0]
        if q:
            s[np.ix_(kk,pos)]=np.rint(s[np.ix_(kk,pos)].astype(float)*131072)/131072
        start[q]=gripper(s,c%5,ge[0])[0]
    material=a['base']
    base=material['geom'].numpy()
    origins=material['origins'].numpy()
    assert origins.shape==(160,3) and np.unique(origins,axis=0).shape==(160,3)
    assert base.ndim==2 and base.shape[0]==160
    vals=[material[k].numpy().reshape(160,-1) for k in PARAMS]
    assert (vals[-1]==.75).all() and (base==.75).any(1).all()
    init=np.column_stack(vals[:2])
    assert (init>=.4).all() and (init<=1.).all()
    assert (np.ptp(init.reshape(20,8,-1),axis=1)>0).all()
    src=root/'case120matter'/'pilota.pt'
    assert a['reference']==digest(src)==REFERENCE
    m=torch.load(src,map_location='cpu',weights_only=True)
    np.testing.assert_array_equal(base,m['base']['materials'][kk,:,0].numpy())
    for k in range(3):
        np.testing.assert_array_equal(vals[k],m['history'][k][1]['selected'][kk].numpy())
    assert init.shape==(160,2) and base.shape==(160,14)
    is_control=np.zeros((160,14,2),bool)
    for k,slot in enumerate((13,12)):
        np.testing.assert_array_equal(m['base']['binding'][:,slot].numpy(),m['history'][k][1]['map'][:,0].numpy())
        is_control[:,slot,k]=True
    refreshed=np.zeros((len(ITEMS),2,3),np.int64)
    assert (is_control.sum(2)<=1).all()
    assert is_control.any(2).any(1).all()
    gbase=a['rows'][0]
    calls=[]
    obs=np.full((64,len(ITEMS),8,6),np.nan)
    offsets={}
    residual={}
    live=np.full((20,len(ITEMS),8,len(pos)),np.nan)
    for i in col:
        ids=groups[:,i].repeat(8)
        actives=sel[:,i]
        for item in treat:
            r=a['rows'][len(calls)]
            assert (r['index'],r['mode'])==(i,ITEMS[item])
            geo=r['geom'].numpy()
            if item<16:
                shift=item if item<8 else 15-item
                goal=init[(np.arange(160)//8)*8+(np.arange(160)+shift)%8]
            elif item in (20,21):
                goal=np.full_like(init,.75)
            else:
                goal=np.full_like(init,{16:.4,17:.7,18:1.,19:.7}[item])
            for lo,hi in [(0,vals[0].shape[1]),(vals[0].shape[1],init.shape[1])]:
                assert (geo[:,:,None]==goal[:,None,lo:hi]).any((1,2)).all()
            target=base.copy()
            line,geom,j=np.where(is_control)
            target[line,geom]=goal[line,j]
            np.testing.assert_array_equal(geo,target)
            y,p,x,q,aux,lim,relative=[r[v].numpy() for v in ('y','start','post','q','aux','limit','relative')]
            assert y.shape==(LANES,6) and y.dtype==np.bool_ and not y[:,[0,5]].any()
            assert aux.shape==(LANES,len(AUX)) and p.shape==(LANES,len(INITIAL))
            assert x.shape==(LANES,len(COLS)) and lim.shape==(LANES,7) and relative.shape==(160,72)
            assert all(v.dtype==np.float32 and np.isfinite(v).all() for v in (p,x,q,aux,lim,relative))
            later=r['after_mu'].numpy()
            assert later.shape==target.shape
            assert np.isfinite(later).all()
            assert ((later==target)|(later==base)).all()
            done=y[kk].any(1)
            for stop in range(2):
                m=(done==stop)
                restored=(later==base).all(1)&(target!=base).any(1)
                changed=(later!=target).any(1)
                refreshed[item,stop]+=[m.sum(),(m&changed).sum(),(m&restored).sum()]
            rounded=item==19
            s[kk]=state[ids]
            if rounded:
                s[np.ix_(kk,pos)]=np.rint(s[np.ix_(kk,pos)].astype(float)*131072)/131072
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
            np.testing.assert_allclose(p[:,9],s[:,20],atol=1.e-7,rtol=0)
            np.testing.assert_allclose(p[:,6:9]*1000,start[rounded],atol=.03,rtol=0)
            np.testing.assert_array_equal(relative[:,13:31],s[kk,13:31])
            np.testing.assert_array_equal(relative[:,[44,58]],s[kk][:,[44,58]])
            np.testing.assert_allclose(relative[:,pos],s[kk][:,pos],atol=2.e-5,rtol=0)
            v=relative[:,pos].reshape(20,8,-1)
            if i:
                np.testing.assert_array_equal(live[:,item],v)
            live[:,item]=v
            if item not in offsets:
                offsets[item]=np.ptp(v,axis=1).max()
                residual[item]=np.abs(v-state[j0][:,pos].reshape(20,8,-1)).max()
            fields=np.column_stack([y[:,1:5],x[:,7],np.max(np.abs(aux[:,:7]),axis=1)])
            obs[groups[actives,i],item]=fields[layout[actives]]
            calls.append(f'FRICTION_BATCH {i} {ITEMS[item]} {int(actives.sum())} {y[kk].sum(0).tolist()}')
    assert calls==[k for k in lines if k.startswith('FRICTION_BATCH ')]
    for m in treat:
        if m!=19:
            np.testing.assert_array_equal(live[:,m],live[:,0])
    stored=groups[sel & np.isin(np.arange(6),list(col))]
    assert np.isfinite(obs[stored][:,list(treat)]).all() and len(d['labels'])==64
    meta=dict(reference=REFERENCE,post_material=refreshed,log=digest(log),source=h,guard=GUARD,design=DESIGN,collector=SCAN,phase=phase,batches=len(calls),
              gpu=int(gpu),items=[ITEMS[t] for t in treat],commands=len(stored),slots=20,lanes=8,active=len(stored)*len(treat)*8,
              shape_columns=[v.shape[1] for v in vals],geometry_counts=np.unique(is_control.any(2).sum(1)),
              roots_range_um=[offsets[n]*1.e6 for n in (0,19)],roots_shift_um=[residual[n]*1.e6 for n in (0,19)],
              profiles=init.reshape(20,8,-1),held_columns=vals[0].shape[1],
              order=[d['labels'][u]['key'] for u in groups[:,0]])
    return d['labels'],obs,meta


def contrast(x):
    assert x.ndim==4 and x.shape[1:]==(2,8,8)
    assert ((x==0)|(x==1)).all()
    z=x.astype(float)
    def varying(v):
        n=v.sum(-1)
        return dict(lines=n.size,mixed=((n>0)&(n<8)).sum(),pairs=n.size*28,flips=(n*(8-n)).sum(),
                    by_pass=((n>0)&(n<8)).sum((0,2)))
    return dict(moving_profile=varying(z),moving_lane=varying(z.swapaxes(2,3)),
                repeat_pairs=len(z)*64,repeat_flips=(z[:,0]!=z[:,1]).sum(),forces=z.sum())


def crossed(z):
    x=np.empty((len(z),2,8,8),z.dtype)
    assert z.shape==(len(z),16,8)
    for r in range(2):
        for lane in range(8):
            for profile in range(8):
                j=(profile-lane)%8
                x[:,r,lane,profile]=z[:,j if r==0 else 15-j,lane]
    return x


def report(labels,obs,meta):
    if meta['phase']=='pilot':
        return value(dict(proof=meta))
    assert np.isfinite(obs).all() and obs.shape==(64,22,8,6)
    speed,force,out,ok=np.moveaxis(obs[:,:,:,:4].astype(bool),3,0)
    assert np.array_equal(obs[:,:,:,4]>50,force) and np.array_equal(obs[:,:,:,5]>1,speed)
    code=speed.astype(int)+2*force+4*out+8*ok
    x=crossed(force[:,:16])
    assert np.array_equal(x[:,0].diagonal(axis1=1,axis2=2),force[:,0])
    assert np.array_equal(x[:,1].diagonal(axis1=1,axis2=2),force[:,15])
    groups={}
    rows=[]
    for i,item in enumerate(labels):
        k='always' if item['witness']==4 else 'varied' if item['first'] else 'same_slot_success'
        assert (item['orig']==1)==item['first']==(k!='same_slot_success')
        groups.setdefault(k,[]).append(i)
        rows.append(dict(key=item['key'],trial=item['case'],kind=k,task=item['task'],code=code[i],
                         force=obs[i,:,:,4],cross=contrast(x[i:i+1])))
    ans={}
    for k,idx in groups.items():
        m=force[idx]
        a=contrast(x[idx])
        a.update(n=len(idx),slots=len(set(labels[i]['key'] for i in idx)),
                 by_mode=m.sum((0,2)),mixed=np.ptp(m.astype(int),axis=2).sum(0),
                 changed=(m[:,21]!=m[:,20]).sum(),rounded_change=(m[:,17]!=m[:,19]).sum())
        ans[k]=a
    assert [ans[k]['n'] for k in ('varied','always','same_slot_success')]==[26,9,29]
    return value(dict(proof=meta,rows=rows,groups=ans))


if __name__=='__main__':
    torch.set_num_threads(2)
    summary=report(*verify(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:6]))
    with Path(sys.argv[6]).open('x') as f:
        json.dump(summary,f,allow_nan=False,sort_keys=True,separators=(',',':'))
        f.write('\n')
    p=summary['proof']
    print(p['shape_columns'],p['geometry_counts'],p['roots_range_um'],p['roots_shift_um'])
    for k,v in summary.get('groups',{}).items():
        print(k,v)
