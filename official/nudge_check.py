"""Check exact layout, terminal flags and movement size before counting any outcomes."""
from pathlib import Path
import sys,json
import numpy as np
import torch
from nudge_design import REPS,VAR,BASE,design,TRAIN,TARGET
from nudge_replay import LANES,DESIGN,EVAL,READER,MOTION,MODES,STEPS,KEYS,INITIAL,COLS,AUX,digest,which
from case_motion_check import validate
from case_pads import geometry,gripper
from case_card import value

DESIGNER='1fef877078eb086b59becabecb411099b60ca3e1a9c6a9283086f51af1c42865'
COLLECTOR='da7aca92d995573f3434366dfd3cccf89fdb404a483ccda0c2136d955fb9ccb0'


def verify(root,lab,phase,ver,gpu):
    assert phase in ('pilot','formal') and len(ver)==1 and ver.islower() and gpu in ('0','1')
    folder=root/'case120nudge'
    path=folder/'designa.pt'
    assert digest(path)==DESIGN and digest(BASE/'nudge_design.py')==DESIGNER
    ref=torch.load(path,map_location='cpu',weights_only=True)
    plan=design(root,lab)
    assert ref.keys()==plan.keys() and ref['variants']==VAR and len(ref['names'])==50
    for k,v in plan.items():
        if torch.is_tensor(v):
            if k in ('pos','angle','depth'):
                np.testing.assert_allclose(v.numpy(),ref[k].numpy(),atol=1e-8,rtol=0)
            else:
                assert torch.equal(v,ref[k]),k
        else:
            assert v==ref[k],k
    bank=torch.load(root/'target20'/'pool62'/'shared.pt',weights_only=True,map_location='cpu')
    f=folder/(phase+ver+'.pt')
    sha=digest(f)
    key=f'five-nudge120{phase}{ver}-8741'
    log=Path(key+'.log')
    lines=log.read_text(errors='replace').splitlines()
    assert lines.count(f'EVAL_VERIFIED {key} {gpu}')==lines.count(f'MECH_FINISH {key} {sha}')==1
    a=torch.load(f,weights_only=True,mmap=True,map_location='cpu')
    assert a['collector']==COLLECTOR and a['phase']==phase and a['eval']==EVAL and a['reader']==READER
    assert a['design']==DESIGN and a['motion']==MOTION and a['steps']==STEPS==24
    for s,v in zip(('flags','initial','cols','aux'),(KEYS,INITIAL,COLS,AUX)):
        assert a[s]==list(v)
    assert lines.count(f"MECH_SAVED {phase} {len(a['rows'])} {sha}")==1
    assert len(a['rows'])==len(which(phase))*len(MODES)
    u,_=geometry(lab)
    ix,kk=ref['ix'].numpy(),ref['lane'].numpy()
    slots=np.arange(LANES)
    used=np.isin(slots,kk)
    ixorder=kk[np.argsort(ix,kind='stable')]
    assert np.array_equal(np.sort(ix),np.repeat(np.arange(50),REPS))
    assert len(np.unique(ixorder))==len(ix)
    s,c=[bank[k][ref['pad']].numpy().copy() for k in ('state','cells')]
    c[kk]=ref['cells'].numpy()[ix]
    rows=[]
    check=[]
    for i in which(phase):
        s[kk]=ref['states'][i].numpy()[ix]
        for m in MODES:
            row=a['rows'][len(rows)]
            obs=validate(dict(row,group=0,order=0,arm='saved',slot=torch.from_numpy(slots),
                              used=torch.from_numpy(used)),0,0,i,m,'saved',s,c,slots,used,u)
            if rows:
                np.testing.assert_array_equal(obs['limit'],rows[0]['limit'])
                keep=[0,1,2,9,10,11,12]
                np.testing.assert_array_equal(obs['p'][:,keep],rows[0]['p'][:,keep])
                # The very first Euler conversion can differ from the warm path.
                # Hold all position checks exact and require every warm conversion identical.
                if len(rows)==1:
                    first_angle=float(np.abs(obs['p'][:,3:6]-rows[0]['p'][:,3:6]).max())
                    first_chosen=float(np.abs(obs['p'][kk,3:6]-rows[0]['p'][kk,3:6]).max())
                    assert first_angle<1.e-4 and first_chosen<1.e-5
                    np.testing.assert_array_equal(obs['p'][:,6:9],rows[0]['p'][:,6:9])
                else:
                    np.testing.assert_array_equal(obs['p'][:,3:6],rows[1]['p'][:,3:6])
            check.append(f"NUDGE_BATCH {i} {m} {len(kk)} {obs['flags'][kk].sum(0).tolist()}")
            rows.append(obs)
    assert sorted(check)==sorted(t for t in lines if t.startswith('NUDGE_BATCH '))
    proof=dict(design=DESIGN,designer=DESIGNER,collector=COLLECTOR,observer=MOTION,source=sha,log=digest(log),
               phase=phase,gpu=int(gpu),first_euler_rad=first_angle,panel_euler_rad=first_chosen,max_grip_readback_mm=max(p['check'] for p in rows),
               max_hand_err_mm=ref['pos'].max().item(),max_angle_rad=ref['angle'].max().item(),batches=len(rows))
    return ref,rows,ixorder,proof


def pack(ref,rows,select,proof):
    arm=list(which(proof['phase']))
    def take(fn):
        a=np.stack([fn(r)[select] for r in rows])
        return a.reshape(len(arm),2,50,REPS,*a.shape[2:]).swapaxes(1,2).reshape(len(arm),50,2*REPS,*a.shape[2:])
    flags=take(lambda r:r['flags'])
    ends=take(lambda r:r['n'])
    first=take(lambda r:r['x'][r['b']])
    held=take(lambda r:r['p'][:,10:13])
    start=take(lambda r:r['p'][:,6:9])*1000
    travel=np.linalg.norm((first[:,:,:,12:15]-held)*1000,axis=-1)
    force=first[:,:,:,7]
    assert np.array_equal(force>50,flags[:,:,:,2]&(ends==1))
    safe=~flags[:,:,:,1:4].any(-1)
    success=safe&flags[:,:,:,4]
    assert (ends[safe&~success]==24).all()
    order=np.array([1,2,4,8,16,32])
    code=(flags.astype(np.int64)*order).sum(-1)
    depth=ref['depth'].numpy()[arm]
    data={}
    for j,name in enumerate(ref['names']):
        rows=[]
        for p,i in enumerate(arm):
            # Preserve both simultaneous flags and the original lane pairing.
            rows.append(dict(row=i,safe=safe[p,j].sum(),success=success[p,j].sum(),
                first_force=(force[p,j]>50).sum(),oob=flags[p,j,:,3].sum(),
                speed=flags[p,j,:,1].sum(),force=flags[p,j,:,2].sum(),
                displacement_mm=np.quantile(travel[p,j],[0,.5,1]),step1_N=np.quantile(force[p,j],[0,.5,1]),
                depth_mm=depth[p,j],estimate_mm=np.median(start[p,j],axis=0),
                mask=code[p,j],steps=ends[p,j]))
        assert rows[0]['row']==0 and rows[-1]['row']==31
        data[name]=dict(task=int(ref['cells'][j]%5),tag=int(ref['cells'][j]//5),rows=rows)
    return value(dict(proof=proof,order=arm,shifts=VAR,flags=KEYS,modes=MODES,repeats=REPS,main=[*TARGET,*TRAIN],
                      repeat_mask_diffs=(code[-1]!=code[0]).sum(),repeat_step_diffs=(ends[-1]!=ends[0]).sum(),
                      cases=data))


if __name__=='__main__':
    torch.set_num_threads(2)
    result=pack(*verify(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:6]))
    with Path(sys.argv[6]).open('x') as f:
        json.dump(result,f,allow_nan=False,sort_keys=True,separators=(',',':'))
        f.write('\n')
    print(result['proof'])
    print('repeat',result['repeat_mask_diffs'],result['repeat_step_diffs'])
    for k in result['main']:
        print(k,*[str(x['row'])+'='+str(x['success'])+'/'+str(x['safe']) for x in result['cases'][k]['rows'] if x['row']==0 or x['safe']==16][:6])
