"""Independently align stored bank slots and verify each command, pose and termination in the paired trial."""
from pathlib import Path
import sys,json,hashlib
import torch
import numpy as np
from ease_replay import BASE,EVAL,BANK,GUARD,READER,DESIGN,OBSERVER,KEYS,INITIAL,COLS,AUX,LANES,BLOCK
from ease_replay import MODEL,KEY,digest,SEEDS
from case_original import classify,win
from case_check import batches
from pose_check import metrics,safety
from case_card import value
from case_pads import geometry,gripper
from guard import limits,execute

PILOT='53fcd8e11d579fabc35455dea934dccf9b1f542d1359cb666f9ca560d6309ecd'
SCAN='5a89372ebd3cac0ab4905fb8492d7bde58269789fb6f77a531c2b33a76eabdda'


# Held-out formal batches must reproduce the complete pilot solver table in every world.
MATERIAL='ac30e9987d78b2ddb3f7d21b1413029734fea8488009b148f865ea08b35a16f0'


def verify_material(x):
    assert x.shape==(LANES,14,3) and x.dtype==torch.float32 and x.isfinite().all()
    assert torch.equal(x,x[:1].expand_as(x))
    assert x[0,:,0].tolist()==[.5]+[1.]*8+[.75]*5
    assert hashlib.sha256(x.numpy().tobytes()).hexdigest()==MATERIAL


def per_mode(v,k,s,tp,baseline,u):
    size=LANES
    y,p,x,q,aux,lim,n,mu,eps,std,raw,cap=[v[f].numpy() for f in
          ('y','start','path','q','aux','limit','length','mu','eps','scale','raw','bound')]
    assert y.shape==(size,6) and y.dtype==np.bool_ and not y[:,0].any()
    code=classify(y[:,1:],n)
    assert aux.shape==(n.sum(),len(AUX)) and p.shape==(size,len(INITIAL))
    assert x.shape==(n.sum(),len(COLS)) and lim.shape==(size,7)
    assert eps.shape==mu.shape==(n.sum(),8) and raw.shape==(size,8)
    assert std.shape==(8,) and (std>0).all()
    assert all(w.dtype==np.float32 and np.isfinite(w).all() for w in (p,x,q,aux,lim,mu,eps,std,raw,cap))
    assert np.array_equal(q,s[:,13:22]) and (lim>0).all()
    np.testing.assert_allclose(p[:,10:13],s[:,59:62],atol=2.e-5,rtol=0.)
    np.testing.assert_allclose(p[:,9],s[:,20:22].mean(1),atol=1.e-7,rtol=0.)
    grip=gripper(s,tp,u)[0]
    np.testing.assert_allclose(p[:,6:9]*1000,grip,atol=.03,rtol=0)
    np.testing.assert_allclose(cap,limits('cpu',.9).numpy(),rtol=2.e-7,atol=0)
    np.testing.assert_array_equal(lim,baseline['limit'])
    end=n.cumsum()-1
    start=end+1-n
    act=execute(v['mu']+v['eps']*v['scale'],v['bound']).numpy()
    np.testing.assert_allclose(act[start],raw,atol=3.e-6,rtol=1.e-6)
    act[start,:7]*=(.5 if k==2 else 1.)
    np.testing.assert_allclose(act,aux[:,7:],atol=3.e-6,rtol=1.e-6)
    assert (np.abs(aux[:,7:14])<=cap).all()
    bit=np.column_stack([(np.abs(aux[:,:7])>1).any(1),safety(x,metrics(x))])
    np.testing.assert_array_equal(bit[end],y[:,1:5])
    assert int(bit.any(1).sum())==int(y[:,1:5].any(1).sum())
    assert np.array_equal(x[start,7]>50,(code==1)&(n==1))
    np.testing.assert_array_equal(aux[start,7:14],raw[:,:7]*(.5 if k==2 else 1.))
    np.testing.assert_array_equal(aux[start,14],raw[:,7])
    return dict(code=np.where((code==1)&(n>1),5,code),eps=eps[start],p=p,n=n,raw=raw)


def triple(q):
    p=q[0]['p']
    for m in (2,4):
        np.testing.assert_array_equal(q[0]['eps'],q[m]['eps'])
        np.testing.assert_array_equal(q[0]['raw'],q[m]['raw'])
        np.testing.assert_array_equal(p[:,[0,1,2,*range(6,13)]],q[m]['p'][:,[0,1,2,*range(6,13)]])
        assert np.max(np.abs(p[:,3:6]-q[m]['p'][:,3:6]))<1.e-4
    return np.stack([q[m]['code'] for m in (0,2,4)],1)


def unpack(root,lab,phase,ver,gpu):
    assert phase in ('pilot','formal') and len(ver)==1 and ver.islower() and gpu in ('0','1')
    assert digest(BASE/'ease_replay.py')==SCAN and digest(BASE/'follow_replay.py')==OBSERVER
    assert digest(BASE/'guard.py')==GUARD and digest(BASE/'case_replay.py')==READER
    assert digest(BASE/'tapeDesign120.json')==DESIGN
    plan=json.loads((BASE/'tapeDesign120.json').read_bytes())
    assert digest(root/'sevenScale97'/KEY/'model_100000.pt')==MODEL
    f=root/'case120ease'/(phase+ver+'.pt')
    with f.open('rb') as stream:
        h=hashlib.file_digest(stream,'sha256').hexdigest()
    name=f'five-ease120{phase}{ver}-8741'
    log=Path(name+'.log')
    lines=log.read_text(errors='replace').splitlines()
    assert lines.count(f'EVAL_VERIFIED {name} {gpu}')==lines.count(f'MECH_FINISH {name} {h}')==1
    a=torch.load(f,weights_only=True,mmap=True,map_location='cpu')
    binary=PILOT if phase=='pilot' and ver=='a' else SCAN
    assert a['collector']==binary and a['eval']==EVAL and a['reader']==READER and a['guard']==GUARD
    assert a['observer']==OBSERVER and a['model']==MODEL and a['design']==DESIGN and a['phase']==phase
    assert a['flags']==list(KEYS) and a['initial']==list(INITIAL)
    assert a['cols']==list(COLS) and a['aux']==list(AUX)
    assert lines.count(f"MECH_SAVED {phase} {len(a['rows'])} {h}")==1
    limit=40 if phase=='formal' else 2
    assert len(a['rows'])==3*limit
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
            draw=(121600 if phase=='formal' else 121500)+j
            for k in ((0,4,2) if j%2 else (0,2,4)):
                v=a['rows'][len(calls)]
                assert (v['m'],v['seed'],v['block'],v['draw'])==(k,seed+i,seed,draw)
                assert v['bank']==sig and np.array_equal(v['slots'].numpy(),slots)
                assert torch.equal(v['scale'],a['rows'][0]['scale'])
                friction=v['friction']
                assert friction.ndim==3 and friction.shape[0]==LANES and friction.shape[2]==3
                verify_material(friction)
                if k==0:
                    anchor=v
                    assert v['noise'] not in seen
                    seen.add(v['noise'])
                assert torch.equal(friction,anchor['friction']) and v['noise']==anchor['noise']
                q[k]=per_mode(v,k,s,tp,baseline,u)
                calls.append(f"EASE_BATCH {j} {seed} {i} {k} {len(v['path'])} {v['y'].sum(0).tolist()}")
            out=triple(q)
            records.append(dict(sid=sid,task=tp,old=hist,selected=selected,near=near,out=out,
                                step=np.stack([q[k]['n'] for k in (0,2,4)],1)))
            proof.append(dict(bank=sig,reference=reference['record'],noise=anchor['noise'],draw=draw,
                              friction=hashlib.sha256(anchor['friction'].numpy().tobytes()).hexdigest(),
                              first=hashlib.sha256(q[0]['raw'].tobytes()).hexdigest()))
    assert len(seen)==limit and calls==[l for l in lines if l.startswith('EASE_BATCH ')]
    data={k:np.concatenate([p[k] for p in records]) for k in records[0]}
    meta=dict(log=digest(log),collector=binary,design=DESIGN,model=MODEL,source=h,phase=phase,device=int(gpu),
              observer=OBSERVER,keys=proof,batches=limit,executed=data['step'].sum(0))
    return data,meta

ARM=('original','half','repeat')
GROUP=('all','unseen','aligned','unaligned')
N=5000
RNG=120667


def keysets(z):
    k=z['sid']
    oldkey=np.unique(k[z['selected']])
    other=~np.isin(k,oldkey)
    g=dict(all=np.ones(len(k),bool),unseen=other,aligned=z['near'],unaligned=~z['near'],seen=~other)
    for task in range(5):
        a=z['task']==task
        g[f't{task}']=a
        for q in ('unseen','aligned','unaligned','seen'):
            g[f't{task}_{q}']=a&g[q]
    return g


def panel(z,mask):
    r=z['out'][mask].astype(int)
    assert ((r>=0)&(r<=5)).all()
    counts=np.array([np.bincount(v,minlength=6) for v in r.T])
    pairs={str(i)+str(j):np.bincount(6*r[:,i]+r[:,j],minlength=36).reshape(6,6)
           for i,j in [(0,1),(2,1),(0,2)]}
    u=(r==0).astype(float)
    w=u[:,1]-(u[:,0]+u[:,2])/2
    return dict(n=len(r),slots=len(np.unique(z['sid'][mask])),counts=counts,cross=pairs,delta=w.sum(),
                gained=np.maximum(w,0).sum(),lost=-np.minimum(w,0).sum(),repeat=(u[:,2]-u[:,0]).sum())


def compile_rows(z,g):
    sid,first,key=np.unique(z['sid'],return_index=True,return_inverse=True)
    layers=z['sid']//8192*5+z['task']
    assert np.array_equal(layers[first][key],layers)
    mask=np.column_stack([g[k] for k in GROUP]).astype(float)
    counts=np.zeros((len(sid),12))
    a,b,c=(z['out']==0).astype(float).T
    np.add.at(counts,key,np.hstack([mask,mask*(b-(a+c)/2)[:,None],mask*(c-a)[:,None]]))
    return counts,layers[first]


def ratio(totals):
    n=totals[:,:4]
    assert (n>0).all()
    return np.hstack([totals[:,4:8]/n,totals[:,8:]/n])*100


def boot(counts,layers,n=N):
    v=ratio(counts.sum(0,keepdims=True))[0]
    rng=np.random.default_rng(RNG)
    sets=[counts[layers==t] for t in np.unique(layers)]
    values=[]
    for k in range(0,n,50):
        batch=min(50,n-k)
        tot=np.zeros((batch,12))
        for section in sets:
            ids=rng.integers(len(section),size=(batch,len(section)))
            tot+=section[ids].sum(1)
        values.append(ratio(tot))
    draws=np.vstack(values)
    se=draws.std(0,ddof=1)
    use=se>1.e-12
    high=np.abs((draws[:,use]-v[use])/se[use])
    crit=np.quantile(high.max(1),.95) if use.any() else 0.
    keys=[a+'_'+b for a in ('half','repeat') for b in GROUP]
    intervals={k:dict(delta=v[i],se=se[i],interval=[v[i]-crit*se[i],v[i]+crit*se[i]] if use[i] else None)
               for i,k in enumerate(keys)}
    return dict(draws=n,seed=RNG,levels=len(sets),critical=crit,tests=intervals)


def report(z,meta):
    g=keysets(z)
    panels={k:panel(z,m) for k,m in g.items()}
    a=panels['all']
    for pair in [('seen','unseen'),('aligned','unaligned'),[f't{i}' for i in range(5)]]:
        for k in ('n','counts','delta','repeat','gained','lost'):
            np.testing.assert_array_equal(sum(panels[q][k] for q in pair),a[k])
    inference=None
    counts,layers=compile_rows(z,g)
    if meta['phase']=='formal':
        assert a['n']==102400 and a['slots']==37530 and g['seen'].sum()>=35
        assert z['selected'].sum()==35 and panels['seen']['slots']==20
        assert (z['old']!=0).sum()==396 and len(np.unique(layers))==25
        inference=boot(counts,layers)
        for k in GROUP:
            p=panels[k]
            for prefix,d in [('half','delta'),('repeat','repeat')]:
                q=inference['tests'][prefix+'_'+k]
                assert abs(q['delta']-p[d]/p['n']*100)<1.e-10
    return value(dict(proof=meta,panels=panels,inference=inference,
                      clusters=dict(rows=counts.astype(float),layers=layers.astype(int))))


if __name__=='__main__':
    torch.set_num_threads(2)
    obj=report(*unpack(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:6]))
    with Path(sys.argv[6]).open('x') as f:
        json.dump(obj,f,allow_nan=False,sort_keys=True,separators=(',',':'))
        f.write('\n')
    for k in (*GROUP,'seen'):
        v=obj['panels'][k]
        print(k,v['n'],v['delta'],v['repeat'],v['counts'])
    if obj['inference']:
        print(obj['inference'])
