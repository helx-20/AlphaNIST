"""Read back each commanded action, initial geometry and the three safety tests independently."""
import sys,json
from pathlib import Path
import torch
import numpy as np
from follow_replay import BASE,EVAL,BANK,GUARD,READER,DESIGN,CONTROL,KEYS,INITIAL,COLS,AUX,LANES,BLOCK
from follow_replay import MODEL,KEY,FIXED,LEVELS,MULT,stream,grid,digest
from case_original import classify
from pose_check import metrics,safety
from case_card import value
from case_pads import geometry,gripper
from guard import limits,execute

SCAN='5d6a55ed318587a149e37102c87847d7b80a87259bb867f9ab8dcc0f096b4ec7'
SRC='9d1c51ecc9ebc9ad9e1b5a05375ca9bd1508eabaf886e011c1c72f4315970ca9'


def verify(root,lab,phase,ver,gpu):
    assert phase in ('pilot','formal') and len(ver)==1 and ver.islower() and gpu in ('0','1')
    path=root/'case120switch'
    p=path/'designa.pt'
    assert digest(p)==DESIGN and digest(BASE/'guard.py')==GUARD
    d=torch.load(p,map_location='cpu',weights_only=True)
    assert d['design']==SRC==digest(BASE/'switch_design.py')
    assert digest(BASE/'follow_replay.py')==SCAN and digest(BASE/'envelope_replay.py')==CONTROL
    bank=root/'target20'/'pool62'/'shared.pt'
    assert digest(bank)==BANK
    b=torch.load(bank,map_location='cpu',weights_only=True)
    f=root/'case120follow'/(phase+ver+'.pt')
    h=digest(f)
    name=f'five-follow120{phase}{ver}-8741'
    log=Path(name+'.log')
    lines=log.read_text(errors='replace').splitlines()
    assert lines.count(f'EVAL_VERIFIED {name} {gpu}')==lines.count(f'MECH_FINISH {name} {h}')==1
    a=torch.load(f,weights_only=True,mmap=True,map_location='cpu')
    assert a['collector']==SCAN and a['eval']==EVAL and a['reader']==READER and a['guard']==GUARD
    assert a['control']==CONTROL and a['design']==DESIGN and a['phase']==phase
    assert a['flags']==list(KEYS) and a['initial']==list(INITIAL)
    assert a['cols']==list(COLS) and a['aux']==list(AUX)
    assert lines.count(f"MECH_SAVED {phase} {len(a['rows'])} {h}")==1
    assert a['model']==MODEL==digest(root/'sevenScale97'/KEY/'model_100000.pt')
    jobs=list(stream(d,phase))
    assert len(a['rows'])==len(jobs)
    u=geometry(lab)[0]
    calls=[]
    kept=[]
    fixed={}
    for v,(tag,j,k,kk,ix,draw) in zip(a['rows'],jobs):
        assert (v['tag'],v['rep'],v['k'],v['seed'])==(tag,j,k,draw)
        assert torch.equal(kk,v['lanes']) and kk.unique().numel()==kk.numel()==len(ix)
        s=d['states'][0,ix].numpy()
        tp=d['cells'][ix].numpy()%5
        assert np.array_equal(tp,kk.numpy()//BLOCK)
        size=len(kk)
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
        np.testing.assert_array_equal(std,a['rows'][0]['scale'].numpy())
        end=n.cumsum()-1
        start=end+1-n
        act=execute(v['mu']+v['eps']*v['scale'],v['bound']).numpy()
        np.testing.assert_allclose(act[start],raw,atol=3.e-6,rtol=1.e-6)
        if tag=='scale':
            act[start,:7]*=LEVELS[k]
        else:
            act[start]=grid(k,v['bound']).numpy()
        np.testing.assert_allclose(act,aux[:,7:],atol=3.e-6,rtol=1.e-6)
        assert (np.abs(aux[:,7:14])<=cap).all()
        bit=np.column_stack([(np.abs(aux[:,:7])>1).any(1),safety(x,metrics(x))])
        np.testing.assert_array_equal(bit[end],y[:,1:5])
        assert int(bit.any(1).sum())==int(y[:,1:5].any(1).sum())
        assert np.array_equal(x[start,7]>50,(code==1)&(n==1))
        calls.append(f'FOLLOW_BATCH {tag} {j} {k} {draw} {size} {y.sum(0).tolist()}')
        diff={}
        if tag=='scale':
            if k==0:
                fixed[j]=(v,start,n)
            other,begin,length=fixed[j]
            assert other['noise']==v['noise']
            np.testing.assert_array_equal(other['eps'].numpy()[begin],eps[start])
            for key,ary in [('start',p),('raw',raw)]:
                old=other[key].numpy()
                diff[key]=np.abs(old-ary).max()
                diff[key+'_rows']=(old!=ary).any(1).sum()
            np.testing.assert_array_equal(other['start'].numpy()[:,[0,1,2,*range(6,13)]],p[:,[0,1,2,*range(6,13)]])
            assert diff['start']<1.e-5
            diff['inputs_equal']=other['initial']==v['initial']
            # Every usable prefix receives exactly the same Gaussian draws, not merely a shared seed.
            match=np.minimum(n,length)
            def prefix(idx):
                return (idx-match.cumsum()+match).repeat(match)+np.arange(match.sum())
            np.testing.assert_array_equal(other['eps'].numpy()[prefix(begin)],eps[prefix(start)])
        kept.append(dict(tag=tag,j=j,k=k,seed=draw,diff=diff,noise=v['noise'],n=n,code=code,first_clear=~bit[start,:3].any(1),
                    flags=y[:,1:]@np.array([1,2,4,8,16]),first=x[start,7],peak=np.maximum.reduceat(x[:,7],start),
                    last_force=x[end,7],full=np.linalg.norm(raw[:,:7]/cap,axis=1),command=aux[start,14]))
    assert calls==[k for k in lines if k.startswith('FOLLOW_BATCH ')]
    proof=dict(log=digest(log),source=h,guard=GUARD,design=DESIGN,collector=SCAN,phase=phase,model=MODEL,
               gpu=int(gpu),batches=len(calls),std=std,trials=sum(len(w['n']) for w in kept))
    return d['keys'],kept,proof


def outcome(code,n):
    assert code.shape==n.shape and n.min()>=1 and n.max()<=375 and np.isin(code,np.arange(5)).all()
    return np.where((code==1)&(n>1),5,code)


def comparison(base,y):
    assert base.shape==y.shape
    ok=y==0
    return dict(total=ok.size,counts=np.bincount(y.ravel(),minlength=6),
        matrix=np.bincount((base*6+y).ravel(),minlength=36).reshape(6,6),
        gained=((base!=0)&ok).sum(),lost=((base==0)&~ok).sum(),
        first_saved=((base==1)&ok).sum(),first_other=((base==1)&(y!=1)&~ok).sum(),
        flags_changed=(base!=y).sum())


def read(keys,kept,proof):
    modes=sorted(set(q['k'] for q in kept if q['tag']=='scale'))
    panels={}
    for k in modes:
        outcomes=[outcome(t['code'],t['n']).reshape(len(keys),MULT) for t in kept if t['tag']=='scale' and t['k']==k]
        panels[k]=np.concatenate(outcomes,axis=1)
    assert panels[0].shape==(20,96 if proof['phase']=='formal' else 48)
    report={}
    fixed=np.isin(keys,FIXED)
    assert fixed.sum()==2
    for name,use in [('always',fixed),('varied',~fixed)]+[('S%03d'%a,np.array(keys)==a) for a in keys]:
        report[name]={str(k):comparison(panels[0][use],q[use]) for k,q in panels.items()}
    scans={}
    passed={}
    for t in kept:
        if t['tag']=='scan':
            scans.setdefault(t['j'],[]).append(outcome(t['code'],t['n']).reshape(2,256))
            passed.setdefault(t['j'],[]).append(t['first_clear'].reshape(2,256))
    sim=np.stack([np.concatenate(s,axis=1) for s in scans.values()],axis=-1)
    clear=np.stack([np.concatenate(s,axis=1) for s in passed.values()],axis=-1)
    assert clear.shape==sim.shape and (clear[sim==0]).all()
    grid_rows={}
    for u,key in enumerate(FIXED):
        z=sim[u]
        grid_rows['S%03d'%key]=dict(n=len(z),by_run=[np.bincount(w,minlength=6) for w in z.T],
            first_clear=np.bincount(clear[u].sum(1),minlength=3),success=np.bincount((z==0).sum(1),minlength=3),
            after_clear=np.bincount(z[clear[u]],minlength=6),both_success=np.flatnonzero((z==0).all(1)))
    return value(dict(keys=keys,proof=proof,levels=LEVELS,rows=kept,groups=report,grid=grid_rows))


if __name__=='__main__':
    torch.set_num_threads(2)
    result=read(*verify(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:6]))
    with Path(sys.argv[6]).open('x') as f:
        json.dump(result,f,allow_nan=False,sort_keys=True,separators=(',',':'))
        f.write('\n')
    for g in ['always','varied']:
        print(g,[v['counts'] for v in result['groups'][g].values()])
    for name,t in result['grid'].items():
        print(name,t['by_run'],t['success'])
