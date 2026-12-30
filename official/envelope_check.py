"""Use matched actions and the same reset. No identification by the subsequent outcome."""
import json,sys,hashlib
from pathlib import Path
import torch
import numpy as np
from envelope_replay import DESIGN,GUARD,EVAL,READER,BANDS,MODES,BASE,BANK,LANES,BLOCK
from envelope_replay import digest,orders,pattern,KEYS,INITIAL,COLS,AUX,REPS
from guard import limits
from pose_check import metrics,safety
from case_card import value
from case_pads import geometry,gripper

SCAN='05edf3d7439d7206ab7cb67f0be429b71f79b5c3d20f9d0a6c3ee641db36ec8c'


def read(root,lab,phase,ver,gpu):
    assert phase in ('pilot','formal') and len(ver)==1 and ver.islower() and gpu in ('0','1')
    p=root/'case120nudge'/'designa.pt'
    assert digest(p)==DESIGN and digest(BASE/'guard.py')==GUARD
    plan=torch.load(p,map_location='cpu',weights_only=True)
    bank=root/'target20'/'pool62'/'shared.pt'
    assert digest(bank)==plan['bank']==BANK
    b=torch.load(bank,map_location='cpu',weights_only=True)
    f=root/'case120envelope'/(phase+ver+'.pt')
    h=digest(f)
    name=f'five-envelope120{phase}{ver}-8741'
    log=Path(name+'.log')
    lines=log.read_text(errors='replace').splitlines()
    assert lines.count(f'EVAL_VERIFIED {name} {gpu}')==lines.count(f'MECH_FINISH {name} {h}')==1
    a=torch.load(f,weights_only=True,mmap=True,map_location='cpu')
    assert a['collector']==SCAN and a['eval']==EVAL and a['reader']==READER and a['guard']==GUARD
    assert a['design']==DESIGN and a['phase']==phase
    assert a['levels']==BANDS and a['flags']==list(KEYS) and a['initial']==list(INITIAL)
    assert a['cols']==list(COLS) and a['aux']==list(AUX)
    samples,bands=pattern()
    assert torch.equal(a['units'],samples) and a['bands']==bands
    bound=a['bound'].numpy()
    np.testing.assert_allclose(bound,limits('cpu',.9).numpy(),rtol=2e-7,atol=0.)
    assert lines.count(f"MECH_SAVED {phase} {len(a['rows'])} {h}")==1
    assert len(a['rows'])==len(orders(phase))*4
    s,c=[b[term][plan['pad']].numpy().copy() for term in ('state','cells')]
    ix,kk=plan['ix'].numpy(),plan['lane'].numpy()
    s[kk]=plan['states'][0,ix].numpy()
    c[kk]=plan['cells'][ix].numpy()
    assert np.array_equal(c%5,np.arange(LANES)//BLOCK)
    u=geometry(lab)[0]
    start=gripper(s,c%5,u)[0]
    assert len(np.unique(kk))==len(kk)==400
    layout=np.stack([kk[ix==i] for i in range(50)],0)
    assert layout.shape==(50,REPS)
    base=a['rows'][0]
    both=[]
    calls=[]
    for off in (0,3):
        same=np.roll(layout,-off,axis=1)
        if off:
            assert not (same==layout).any()
        pack=[]
        for i in orders(phase):
            frames=[]
            for m in MODES:
                r=a['rows'][len(calls)]
                assert (r['index'],r['shift'],r['mode'])==(i,off,m)
                y,p,x,q,aux,lim=[r[v].numpy() for v in ('y','start','post','q','aux','limit')]
                assert y.shape==(LANES,6) and y.dtype==np.bool_ and not y[:,[0,5]].any()
                assert aux.shape==(LANES,len(AUX)) and p.shape==(LANES,len(INITIAL))
                assert x.shape==(LANES,len(COLS)) and lim.shape==(LANES,7)
                assert all(v.dtype==np.float32 and np.isfinite(v).all() for v in (p,x,q,aux,lim))
                assert np.array_equal(q,s[:,13:22]) and (lim>0).all()
                angle=np.zeros((LANES,7),np.float32)
                angle[same]=samples[i].numpy()*bound
                np.testing.assert_array_equal(aux[:,7:14],angle)
                assert (np.abs(angle)<=bound).all() and (aux[:,14]==(1 if m=='open' else -1)).all()
                np.testing.assert_array_equal(safety(x,metrics(x)),y[:,2:5])
                np.testing.assert_array_equal((np.abs(aux[:,:7])>1).any(1),y[:,1])
                np.testing.assert_array_equal(lim,base['limit'].numpy())
                # The first Euler conversion takes a different numerical path.
                previous=base['start'].numpy()
                np.testing.assert_array_equal(p[:,[0,1,2,*range(6,13)]],previous[:,[0,1,2,*range(6,13)]])
                if len(calls)==1:
                    first_angle=float(np.abs(p[:,3:6]-previous[:,3:6]).max())
                    first_chosen=float(np.abs(p[kk,3:6]-previous[kk,3:6]).max())
                    assert first_angle<1.e-4 and first_chosen<1.e-5
                elif len(calls)>1:
                    np.testing.assert_array_equal(p,a['rows'][1]['start'].numpy())
                np.testing.assert_allclose(p[:,10:13],s[:,59:62],atol=2.e-5,rtol=0)
                np.testing.assert_allclose(p[:,9],s[:,20],atol=1.e-7,rtol=0)
                np.testing.assert_allclose(p[:,6:9]*1000,start,atol=.03,rtol=0)
                fields=np.column_stack([y[:,1:5],x[:,7],np.max(np.abs(aux[:,:7]),axis=1)])
                frames.append(fields[same])
                calls.append(f'ENVELOPE_BATCH {off} {i} {m} {len(kk)} {y[kk].sum(0).tolist()}')
            pack.append(np.stack(frames,axis=1))
        both.append(np.stack(pack,axis=1))
    assert sorted(calls)==sorted(k for k in lines if k.startswith('ENVELOPE_BATCH '))
    obs=np.stack(both,axis=4)
    assert obs.shape==(50,len(orders(phase)),2,REPS,2,6)
    meta=dict(log=digest(log),source=h,guard=GUARD,design=DESIGN,collector=SCAN,phase=phase,batches=len(calls),
              gpu=int(gpu),modes=MODES,rotation=3,first_euler_rad=first_angle,panel_euler_rad=first_chosen,limit=bound,grid=hashlib.sha256(samples.numpy().tobytes()).hexdigest())
    return plan['names'],obs,np.array(bands)[list(orders(phase))],meta


def summarize(z):
    assert z.ndim==3 and z.shape[1:]==(2,6)
    speed,force,out,ok=np.moveaxis(z[:,:,:4].astype(bool),2,0)
    assert np.array_equal(z[:,:,4]>50,force) and np.array_equal(z[:,:,5]>1,speed)
    safe=~(speed|force|out)
    win=ok&safe
    y=speed.astype(int)+force*2+out*4+ok*8
    rows={k:np.bincount(m.sum(1),minlength=3) for k,m in
          [('safe',safe),('success',win),('force',force),('speed',speed),('outside',out)]}
    assert all(f.sum()==len(z) for f in rows.values())
    return dict(n=len(z),pairs=rows,mask=np.bincount(y.ravel(),minlength=16),
                newtons=np.quantile(z[:,:,4],[0,.5,1]),speed_ratio=np.quantile(z[:,:,5],[0,.5,1]),
                minimum_worse_force=np.min(z[:,:,4].max(1)),different=(y[:,0]!=y[:,1]).sum(),
                first_safe_pair=int(np.flatnonzero(safe.all(1)).min(initial=len(z))),
                mask_receipt=hashlib.sha256(y.astype(np.uint8).tobytes()).hexdigest())


def table(names,z,bands,meta):
    assert len(set(names))==len(names)==len(z)==50 and np.all(bands[1:-1]>0)
    assert bands[0]==0 and bands[-1]==4 and not (bands[1:-1]==4).any()
    out={}
    for name,case in zip(names,z):
        item={}
        for i,tag in enumerate(BANDS):
            item[tag]=summarize(case[bands==i].reshape(-1,2,6))
        item['all']=summarize(case[1:-1].reshape(-1,2,6))
        for j,key in enumerate(MODES):
            item[key]=summarize(case[1:-1,j].reshape(-1,2,6))
        for fields in [BANDS[1:-1],MODES]:
            for k,v in item['all']['pairs'].items():
                np.testing.assert_array_equal(sum(item[t]['pairs'][k] for t in fields),v)
        assert item['all']['n']==(96 if meta['phase']=='pilot' else 1024)
        item['restored_diff']=(case[0,:,:,:,:4]!=case[-1,:,:,:,:4]).any(-1).sum()
        out[name]=item
    return value(dict(proof=meta,cases=out))


if __name__=='__main__':
    torch.set_num_threads(2)
    data=table(*read(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:6]))
    with Path(sys.argv[6]).open('x') as f:
        json.dump(data,f,allow_nan=False,sort_keys=True,separators=(',',':'))
        f.write('\n')
    for name,row in data['cases'].items():
        if name.startswith('C'):
            continue
        v=row['all']
        print(name,v['pairs']['safe'],v['pairs']['success'],round(v['minimum_worse_force'],2),row['restored_diff'])
