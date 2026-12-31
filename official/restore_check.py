"""Rebuild slots, materials, end states and all four orders from the two-condition replay."""
from pathlib import Path
import sys,json,hashlib
import torch
import numpy as np
from restore_mu import BASE,EVAL,BANK,GUARD,READER,DESIGN,OBSERVER,KEYS,INITIAL,COLS,AUX,LANES,BLOCK
from restore_mu import MODEL,KEY as MODEL_KEY,digest,PLAN,SOURCE,prior,REFERENCE
from case_lift import SEEDS
from ease_check import per_mode,verify_material
from case_original import classify,win
from case_check import batches
from case_card import value
from case_pads import geometry
from probe_stats import intervals

SCAN='24e377ae57a65225036ed007f5480009e41b32abcc2596f45d5f76af68775d09'
CHECK='8a03fccaa6d0f367659a7144d580f39c67fa81203db7aabe56bde6ff54270309'
KEY=('ok','unsafe','timeout','force','excess',*(f't{i}' for i in range(5)))
N=5000
RNG=120731


def verify_exposure(v,z,k):
    mat=v['friction'].clone()
    assert mat.shape==(LANES,14,3) and k in range(4)
    mask=mat[:,[13,12],0]
    assert torch.equal(mask,z if k>=2 else torch.full_like(z,.75))
    mat[:,[13,12],0]=.75
    verify_material(mat)
    assert v['mismatch'].shape==(375,2,2) and v['mismatch'].dtype==torch.int64
    assert not v['mismatch'].any()
    length=v['length']
    assert length.shape==(LANES,) and length.min()>=1 and length.max()<=375
    live=torch.bincount(length.long(),minlength=376)[1:].flip(0).cumsum(0).flip(0)
    assert v['live'].dtype==torch.int64 and torch.equal(live,v['live'])
    assert int(live.sum())==len(v['path'])


def four(q):
    assert set(q)==set(range(4))
    p=q[0]['p']
    for m in (1,2,3):
        np.testing.assert_array_equal(q[0]['eps'],q[m]['eps'])
        np.testing.assert_array_equal(q[0]['raw'],q[m]['raw'])
        np.testing.assert_array_equal(p[:,[0,1,2,*range(6,13)]],q[m]['p'][:,[0,1,2,*range(6,13)]])
        assert np.max(np.abs(p[:,3:6]-q[m]['p'][:,3:6]))<1.e-4
    return np.stack([q[m]['code'] for m in range(4)],1)


def unpack(root,lab,phase,ver,gpu):
    assert phase in ('pilot','formal') and len(ver)==1 and ver.islower() and gpu in ('0','1')
    assert digest(BASE/'ease_replay.py')==SOURCE and digest(BASE/'restore_mu.py')==SCAN and digest(BASE/'follow_replay.py')==OBSERVER
    assert digest(BASE/'guard.py')==GUARD and digest(BASE/'case_replay.py')==READER
    assert digest(BASE/'tapeDesign120.json')==DESIGN
    assert digest(BASE/'RESTORE_MU_PLAN_CN.md')==PLAN and digest(BASE/'ease_check.py')==CHECK
    startup,_=prior(root,torch)
    plan=json.loads((BASE/'tapeDesign120.json').read_bytes())
    assert digest(root/'sevenScale97'/MODEL_KEY/'model_100000.pt')==MODEL
    f=root/'case120restore'/(phase+ver+'.pt')
    with f.open('rb') as stream:
        h=hashlib.file_digest(stream,'sha256').hexdigest()
    name=f'five-restore120{phase}{ver}-8741'
    log=Path(name+'.log')
    lines=log.read_text(errors='replace').splitlines()
    assert lines.count(f'EVAL_VERIFIED {name} {gpu}')==lines.count(f'MECH_FINISH {name} {h}')==1
    a=torch.load(f,weights_only=True,mmap=True,map_location='cpu')
    assert a['reference']==REFERENCE and a['plan']==PLAN and a['previous']==SOURCE
    assert a['collector']==SCAN and a['eval']==EVAL and a['reader']==READER and a['guard']==GUARD
    assert a['observer']==OBSERVER and a['model']==MODEL and a['design']==DESIGN and a['phase']==phase
    assert a['flags']==list(KEYS) and a['initial']==list(INITIAL)
    assert a['cols']==list(COLS) and a['aux']==list(AUX)
    assert lines.count(f"MECH_SAVED {phase} {len(a['rows'])} {h}")==1
    limit=40 if phase=='formal' else 2
    assert len(a['rows'])==4*limit
    u=geometry(lab)[0]
    calls=[]
    seen=set()
    records=[]
    proof=[]
    for b,seed in enumerate(SEEDS):
        if b*8>=limit:
            break
        bank=root/'fiveBanks'/str(seed)/'bank.pt'
        sig=digest(bank)
        source=torch.load(bank,weights_only=True,map_location='cpu')
        batches_in=batches(root,seed,'policy')
        for i in range(8 if phase=='formal' else 2):
            old,baseline,reference=next(batches_in)
            j=b*8+i
            assert reference==plan['records'][j]['proof'] and sig==reference['bank']
            slots=np.array(old['slots'])
            s=source['state'].numpy()[slots]
            tp=source['cells'].numpy()[slots]%5
            assert np.array_equal(tp,np.arange(LANES)//BLOCK)
            old_n=np.array(old['length'])
            hist=classify(np.array(old['outcome'],bool),old_n)
            selected=(hist==1)&(old_n==1)
            sid=slots+b*8192
            near=win(np.asarray(old['start_xy_z_tilt'],np.float32))
            q={}
            draw=(127600 if phase=='formal' else 127500)+j
            for pos,k in enumerate((2,0,1,3) if j%2 else (0,2,3,1)):
                v=a['rows'][len(calls)]
                assert (v['m'],v['seed'],v['block'],v['draw'])==(k,seed+i,seed,draw)
                assert v['bank']==sig and np.array_equal(v['slots'].numpy(),slots)
                assert torch.equal(v['scale'],a['rows'][0]['scale'])
                friction=v['friction']
                assert friction.ndim==3 and friction.shape[0]==LANES and friction.shape[2]==3
                verify_exposure(v,startup,k)
                if pos==0:
                    anchor=v
                    assert v['noise'] not in seen
                    seen.add(v['noise'])
                assert v['noise']==anchor['noise']
                q[k]=per_mode(v,0,s,tp,baseline,u)
                calls.append(f"RESTORE_BATCH {j} {seed} {i} {k} {len(v['path'])} {v['y'].sum(0).tolist()}")
            out=four(q)
            records.append(dict(sid=sid,task=tp,old=hist,selected=selected,near=near,out=out,sequence=np.full(LANES,j%2),
                                step=np.stack([q[k]['n'] for k in range(4)],1)))
            proof.append(dict(bank=sig,reference=reference['record'],noise=anchor['noise'],draw=draw,
                              friction=[hashlib.sha256(w['friction'].numpy().tobytes()).hexdigest() for w in a['rows'][4*j:4*j+4]],
                              first=hashlib.sha256(q[0]['raw'].tobytes()).hexdigest()))
    assert len(seen)==limit and calls==[l for l in lines if l.startswith('EASE_BATCH ')]
    data={k:np.concatenate([p[k] for p in records]) for k in records[0]}
    meta=dict(prior=REFERENCE,rule=PLAN,previous=SOURCE,inspected=CHECK,log=digest(log),collector=SCAN,design=DESIGN,model=MODEL,source=h,phase=phase,device=int(gpu),
              observer=OBSERVER,keys=proof,batches=limit,executed=data['step'].sum(0))
    return data,meta


def observations(z):
    y=z['out']
    assert y.shape==(len(z['sid']),4) and np.isin(y,np.arange(6)).all()
    ok=y==0
    timeout=y==4
    unsafe=~(ok|timeout)
    force=(y==1)|(y==5)
    w=np.array([-.5,-.5,.5,.5])
    cross=((ok[:,2:,None]!=ok[:,None,:2]).mean((1,2)))
    within=(np.abs(ok[:,0].astype(float)-ok[:,1])+np.abs(ok[:,2].astype(float)-ok[:,3]))/2
    out=np.column_stack([ok@w,unsafe@w,timeout@w,force@w,cross-within])
    assert (out[:,:3].sum(1)==0).all()
    # For two independent draws per condition these products estimate squared differences.
    a,b,c,d=ok.astype(float).T
    assert np.array_equal(out[:,4],(2*(a*b+c*d)-(a+b)*(c+d))/2)
    return out,cross,within


def panel(z,mask):
    y=z['out'][mask]
    r=(y==0).astype(int)
    counts=np.stack([np.bincount(v,minlength=6) for v in y.T])
    x,c,w=observations(z)
    ties=[(r[:,i]!=r[:,j]).sum() for i,j in [(0,1),(2,3)]]
    net=r[:,2:].mean(1)-r[:,:2].mean(1)
    full=np.zeros((6,6),int)
    for i in (0,1):
        for j in (2,3):
            full+=np.bincount(y[:,i]*6+y[:,j],minlength=36).reshape(6,6)
    assert 4*c[mask].sum()==full[0,1:].sum()+full[1:,0].sum()
    assert 4*net.sum()==full[1:,0].sum()-full[0,1:].sum()
    assert 2*w[mask].sum()==sum(ties)
    assert net.sum()==x[mask,0].sum()
    assert (full.sum(0)==2*counts[2:].sum(0)).all() and (full.sum(1)==2*counts[:2].sum(0)).all()
    return dict(n=len(y),slots=len(np.unique(z['sid'][mask])),counts=counts,cross=full,
                delta=x[mask].sum(0),repeats=ties,between=c[mask].sum(),within=w[mask].sum(),
                mean_gain=full[1:,0].sum()/4,mean_loss=full[0,1:].sum()/4)


def compact(z):
    v=observations(z)[0]
    layers=z['sid']//8192*5+z['task']
    sid,first,rev=np.unique(z['sid'],return_index=True,return_inverse=True)
    assert np.array_equal(layers[first][rev],layers)
    sums=np.zeros((len(sid),6))
    np.add.at(sums,rev,np.column_stack([np.ones(len(v)),v]))
    return sums,layers[first]


def boot(sums,layers,n=N):
    assert n>=100 and n%50==0 and np.array_equal(np.unique(layers),np.arange(25))
    rng=np.random.default_rng(RNG)
    inner=np.empty((25,1+n,5))
    assert sums.shape==(len(layers),6) and sums[:,0].min()>0 and np.isfinite(sums).all()
    for t in range(25):
        group=sums[layers==t]
        q=group.sum(0)
        assert q[0]==sums[:,0].sum()/25
        inner[t,0]=q[1:]/q[0]
        for j in range(1,n+1,50):
            m=rng.integers(len(group),size=(50,len(group)))
            a=group[m].sum(1)
            inner[t,j:j+50]=a[:,1:]/a[:,:1]
    full=np.column_stack([inner.mean(0),inner[:,:,0].reshape(5,5,n+1).mean(0).T])*100.
    assert full.shape==(n+1,10)
    np.testing.assert_allclose(full[:,0],full[:,5:].mean(1),rtol=0,atol=1.e-11)
    result=intervals(dict(zip(KEY,full[0],strict=True)),dict(zip(KEY,full[1:].T,strict=True)),KEY)
    return dict(**result,rng=RNG,draws=n)


def report(z,meta):
    masks={'all':np.ones(len(z['sid']),bool)}
    masks.update({f't{i}':z['task']==i for i in range(5)})
    masks.update({f'order{i}':z['sequence']==i for i in range(2)})
    groups={k:panel(z,q) for k,q in masks.items()}
    a=groups['all']
    for name,m in (('order',2),('t',5)):
        for f in ('counts','delta','between','within','mean_gain','mean_loss','cross','n'):
            np.testing.assert_array_equal(sum(groups[name+str(i)][f] for i in range(m)),a[f])
    sums,layers=compact(z)
    stats=None
    if meta['phase']=='formal':
        assert a['n']==102400 and a['slots']==37530 and (z['old']!=0).sum()==396
        stats=boot(sums,layers)
        for j,k in enumerate(KEY):
            r=a if j<5 else groups[k]
            assert abs(stats['items'][k]['pp']-100*r['delta'][j if j<5 else 0]/r['n'])<1.e-9
    else:
        assert meta['phase']=='pilot' and a['n']==5120
    return value(dict(proof=meta,groups=groups,stats=stats,clusters=dict(sums=sums,layers=layers)))


if __name__=='__main__':
    torch.set_num_threads(2)
    obj=report(*unpack(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:6]))
    with Path(sys.argv[6]).open('x') as f:
        json.dump(obj,f,allow_nan=False,sort_keys=True,separators=(',',':'))
        f.write('\n')
    print(obj['groups']['all']['counts'],obj['groups']['all']['delta'])
    if obj['stats']:print(obj['stats']['critical'],obj['stats']['items']['ok'])
