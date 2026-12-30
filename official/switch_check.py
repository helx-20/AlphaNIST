"""Read back each commanded action, initial geometry and the three safety tests independently."""
import sys,json
from pathlib import Path
import torch
import numpy as np
from switch_replay import BASE,EVAL,BANK,GUARD,READER,DESIGN,CONTROL,KEYS,INITIAL,COLS,AUX,LANES,BLOCK
from switch_replay import ITEMS,OFFSET,moves,digest,choose
from pose_check import metrics,safety
from case_card import value
from case_pads import geometry,gripper,screen
from guard import limits

SCAN='f97fca60b0b618ee36e9d1d288ec5afb1812119c7456a0bc00b0431993c9a1d7'
SRC='9d1c51ecc9ebc9ad9e1b5a05375ca9bd1508eabaf886e011c1c72f4315970ca9'


def verify(root,lab,phase,ver,gpu):
    assert phase=='formal' and len(ver)==1 and ver.islower() and gpu in ('0','1')
    path=root/'case120switch'
    p=path/'designa.pt'
    assert digest(p)==DESIGN and digest(BASE/'guard.py')==GUARD
    d=torch.load(p,map_location='cpu',weights_only=True)
    assert d['design']==SRC==digest(BASE/'switch_design.py')
    assert digest(BASE/'switch_replay.py')==SCAN and digest(BASE/'envelope_replay.py')==CONTROL
    bank=root/'target20'/'pool62'/'shared.pt'
    assert digest(bank)==BANK
    b=torch.load(bank,map_location='cpu',weights_only=True)
    f=path/(phase+ver+'.pt')
    h=digest(f)
    name=f'five-switch120{phase}{ver}-8741'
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
    assert len(a['rows'])==len(col)*len(treat)==78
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
    starts={}
    margins=[]
    for off in range(7):
        state=d['states'][off].numpy()
        np.testing.assert_array_equal(state[groups],np.repeat(state[groups[:,:1]],6,axis=1))
        s[kk]=state[j0]
        starts[off]=gripper(s,c%5,ge[0])[0]
        margins.append(screen(state,d['cells'].numpy(),ge))
    base=a['rows'][0]
    calls=[]
    obs=np.full((64,len(ITEMS),8,6),np.nan)
    for i in col:
        ids=groups[:,i].repeat(8)
        actives=sel[:,i]
        for item in treat:
            r=a['rows'][len(calls)]
            assert (r['index'],r['mode'])==(i,ITEMS[item])
            y,p,x,q,aux,lim=[r[v].numpy() for v in ('y','start','post','q','aux','limit')]
            assert y.shape==(LANES,6) and y.dtype==np.bool_ and not y[:,[0,5]].any()
            assert aux.shape==(LANES,len(AUX)) and p.shape==(LANES,len(INITIAL))
            assert x.shape==(LANES,len(COLS)) and lim.shape==(LANES,7)
            assert all(v.dtype==np.float32 and np.isfinite(v).all() for v in (p,x,q,aux,lim))
            off=OFFSET[item]
            s[kk]=d['states'][off,ids].numpy()
            assert np.array_equal(q,s[:,13:22]) and (lim>0).all()
            act=np.zeros((LANES,8),np.float32)
            act[:,7]=1.
            act[kk]=moves(d,torch.from_numpy(ids),item).numpy()
            np.testing.assert_array_equal(aux[:,7:],act)
            assert (np.abs(act[:,:7])<=limits('cpu',.9).numpy()+1.e-5).all()
            np.testing.assert_array_equal(safety(x,metrics(x)),y[:,2:5])
            np.testing.assert_array_equal((np.abs(aux[:,:7])>1).any(1),y[:,1])
            np.testing.assert_array_equal(lim,base['limit'].numpy())
            previous=base['start'].numpy()
            take=[0,1,2,9,10,11,12]
            np.testing.assert_array_equal(p[:,take],previous[:,take])
            if len(calls)==1:
                first_angle=float(np.abs(p[:,3:6]-previous[:,3:6]).max())
                first_chosen=float(np.abs(p[kk,3:6]-previous[kk,3:6]).max())
                assert first_angle<1.e-4 and first_chosen<1.e-5
            if calls:
                np.testing.assert_array_equal(p[:,3:6],a['rows'][1]['start'].numpy()[:,3:6])
            if off==0:
                np.testing.assert_array_equal(p[:,6:9],previous[:,6:9])
            else:
                np.testing.assert_array_equal(p[:,6:9],a['rows'][item]['start'].numpy()[:,6:9])
            np.testing.assert_allclose(p[:,10:13],s[:,59:62],atol=2.e-5,rtol=0)
            np.testing.assert_allclose(p[:,9],s[:,20],atol=1.e-7,rtol=0)
            np.testing.assert_allclose(p[:,6:9]*1000,starts[off],atol=.03,rtol=0)
            fields=np.column_stack([y[:,1:5],x[:,7],np.max(np.abs(aux[:,:7]),axis=1)])
            obs[groups[actives,i],item]=fields[layout[actives]]
            calls.append(f'SWITCH_BATCH {i} {ITEMS[item]} {int(actives.sum())} {y[kk].sum(0).tolist()}')
    assert calls==[k for k in lines if k.startswith('SWITCH_BATCH ')]
    assert np.isfinite(obs).all() and len(d['labels'])==64
    meta=dict(log=digest(log),source=h,guard=GUARD,design=DESIGN,collector=SCAN,phase=phase,batches=len(calls),
              gpu=int(gpu),items=ITEMS,first_euler_rad=first_angle,panel_euler_rad=first_chosen,
              commands=64,slots=20,lanes=8,active=64*len(ITEMS)*8,copied=(20*6-64)*len(ITEMS)*8)
    return d['labels'],obs,np.stack(margins,1),meta


def summarize(labels,z,margins,meta):
    speed,force,out,ok=np.moveaxis(z[:,:,:,:4].astype(bool),3,0)
    assert np.array_equal(z[:,:,:,4]>50,force) and np.array_equal(z[:,:,:,5]>1,speed)
    safe=~(speed|force|out)
    win=ok&safe
    mask=speed.astype(int)+force*2+out*4+ok*8
    rows=[]
    for i,item in enumerate(labels):
        assert (item['orig']==1)==item['first']
        assert (item['force'][0]>50)==item['first']
        which='always' if item['witness']==4 else 'varied' if item['first'] else 'same_slot_success'
        assert (which!='same_slot_success')==item['first']
        before=safe[i,0]
        base=force[i,0]
        rows.append(dict(key=item['key'],trial=item['case'],kind=which,task=item['task'],witness=item['witness'],
                    previous=item['force'],same_original=int(item['replay']==item['orig']),
                    bits=mask[i],safe=safe[i].sum(1),won=win[i].sum(1),force=force[i].sum(1),
                    quit=(base&safe[i]).sum(1),new=(before&force[i]).sum(1),
                    N=z[i,:,:,4],max_speed=z[i,:,:,5].max(1),mesh=margins[i],
                    repeat_mask_diff=(mask[i,0]!=mask[i,-1]).sum(),repeat_safe_diff=(before!=safe[i,-1]).sum()))
    groups={}
    for kind,n in [('always',9),('varied',26),('same_slot_success',29)]:
        ids=[j for j,v in enumerate(rows) if v['kind']==kind]
        assert len(ids)==n
        groups[kind]=dict(n=n,keys=len(set(rows[j]['key'] for j in ids)),safe=safe[ids].sum((0,2)),
             all_safe=safe[ids].all(2).sum(0),all_force=force[ids].all(2).sum(0),won=win[ids].sum((0,2)),
             mixed=((safe[ids].sum(2)>0)&(safe[ids].sum(2)<8)).sum(0),
             repeat_different=(mask[ids,0]!=mask[ids,-1]).sum(),repeat_total=n*8)
    return value(dict(proof=meta,rows=rows,groups=groups))


if __name__=='__main__':
    torch.set_num_threads(2)
    data=summarize(*verify(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:6]))
    with Path(sys.argv[6]).open('x') as f:
        json.dump(data,f,allow_nan=False,sort_keys=True,separators=(',',':'))
        f.write('\n')
    for k,v in data['groups'].items():
        print(k,v['keys'],v['all_safe'],v['all_force'],v['repeat_different'])
