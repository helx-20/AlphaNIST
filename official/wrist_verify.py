"""Read back each commanded action, initial geometry and the three safety tests independently."""
import sys,json
from pathlib import Path
import torch
import numpy as np
from wrist_trial import BASE,EVAL,BANK,GUARD,READER,DESIGN,CONTROL,KEYS,INITIAL,COLS,AUX,LANES,BLOCK
from wrist_trial import MODEL,KEY,LEVEL,MULT,stream,digest,OBS,DESIGNER
from follow_check import comparison,outcome
from case_original import classify
from pose_check import metrics,safety
from case_card import value
from case_pads import geometry,gripper
from guard import limits,execute

SCAN='7d8a7ae008950fa6bcd14d3b436c79d01511e68a5390a3acb38f1ba6a42d8bc6'
SRC=DESIGNER


def verify(root,lab,phase,ver,gpu):
    assert phase in ('pilot','formal') and len(ver)==1 and ver.islower() and gpu in ('0','1')
    path=root/'case120nudge'
    p=path/'designa.pt'
    assert digest(p)==DESIGN and digest(BASE/'guard.py')==GUARD
    d=torch.load(p,map_location='cpu',weights_only=True)
    assert d['designer']==SRC==digest(BASE/'nudge_design.py')
    assert digest(BASE/'wrist_trial.py')==SCAN and digest(BASE/'envelope_replay.py')==CONTROL
    bank=root/'target20'/'pool62'/'shared.pt'
    assert digest(bank)==BANK
    b=torch.load(bank,map_location='cpu',weights_only=True)
    f=root/'case120wrist'/(phase+ver+'.pt')
    h=digest(f)
    name=f'five-wrist120{phase}{ver}-8741'
    log=Path(name+'.log')
    lines=log.read_text(errors='replace').splitlines()
    assert lines.count(f'EVAL_VERIFIED {name} {gpu}')==lines.count(f'MECH_FINISH {name} {h}')==1
    a=torch.load(f,weights_only=True,mmap=True,map_location='cpu')
    assert a['collector']==SCAN and a['eval']==EVAL and a['reader']==READER and a['guard']==GUARD
    assert a['observer']==OBS==digest(BASE/'follow_replay.py')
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
        s=d['states'][k,ix].numpy()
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
        np.testing.assert_allclose(act,aux[:,7:],atol=3.e-6,rtol=1.e-6)
        assert (np.abs(aux[:,7:14])<=cap).all()
        bit=np.column_stack([(np.abs(aux[:,:7])>1).any(1),safety(x,metrics(x))])
        np.testing.assert_array_equal(bit[end],y[:,1:5])
        assert int(bit.any(1).sum())==int(y[:,1:5].any(1).sum())
        assert np.array_equal(x[start,7]>50,(code==1)&(n==1))
        calls.append(f'WRIST_BATCH {tag} {j} {k} {draw} {size} {y.sum(0).tolist()}')
        diff={}
        if tag=='pose':
            if k==0:
                fixed[j]=(v,start,n)
            other,begin,length=fixed[j]
            assert other['noise']==v['noise']
            np.testing.assert_array_equal(other['eps'].numpy()[begin],eps[start])
            for key,ary in [('start',p),('raw',raw)]:
                old=other[key].numpy()
                diff[key]=np.abs(old-ary).max()
                diff[key+'_rows']=(old!=ary).any(1).sum()
            np.testing.assert_array_equal(other['start'].numpy()[:,[0,1,2,9,10,11,12]],p[:,[0,1,2,9,10,11,12]])
            assert np.abs(other['start'].numpy()[:,3:6]-p[:,3:6]).max()<1.e-5
            if k==31:
                np.testing.assert_array_equal(other['start'].numpy()[:,6:9],p[:,6:9])
            else:
                np.testing.assert_allclose(np.linalg.norm(other['start'].numpy()[:,6:9]-p[:,6:9],axis=1)*1000,
                                            abs(d['variants'][k][1]),atol=.06,rtol=0)
            diff['inputs_equal']=other['initial']==v['initial']
            # Every usable prefix receives exactly the same Gaussian draws, not merely a shared seed.
            match=np.minimum(n,length)
            def prefix(idx):
                return (idx-match.cumsum()+match).repeat(match)+np.arange(match.sum())
            np.testing.assert_array_equal(other['eps'].numpy()[prefix(begin)],eps[prefix(start)])
        kept.append(dict(tag=tag,j=j,k=k,seed=draw,diff=diff,noise=v['noise'],n=n,code=code,first_clear=~bit[start,:3].any(1),
                    flags=y[:,1:]@np.array([1,2,4,8,16]),first=x[start,7],peak=np.maximum.reduceat(x[:,7],start),
                    last_force=x[end,7],full=np.linalg.norm(raw[:,:7]/cap,axis=1),command=aux[start,14]))
    assert calls==[k for k in lines if k.startswith('WRIST_BATCH ')]
    proof=dict(log=digest(log),source=h,guard=GUARD,design=DESIGN,collector=SCAN,phase=phase,model=MODEL,
               gpu=int(gpu),batches=len(calls),std=std,trials=sum(len(w['n']) for w in kept))
    return d['names'],kept,proof


def panel(names,rows,proof,gate):
    n=4 if proof['phase']=='formal' else 1
    levels=LEVEL if n==4 else (0,26,31)
    assert len(names)==len(set(names))==50 and len(rows)==n*len(levels)
    assert set(names)==set(gate['cases'])
    assert [q['k'] for q in rows]==list(levels)*n
    assert all([v['j'] for v in rows if v['k']==k]==list(range(n)) for k in levels)
    keys=gate['cohorts']['gear_train']['names']
    assert len(keys)==10 and len(set(keys))==10
    y={k:np.concatenate([outcome(z['code'],z['n']).reshape(50,MULT) for z in rows if z['k']==k],1) for k in levels}
    valid={k:np.array([gate['cases'][u]['data'][k]['gate']==8 for u in names]) for k in levels}
    np.testing.assert_array_equal(valid[0],valid[31])
    train=[s for s in names if s.startswith(('T','V'))]
    use={'all':list(names),'gears':['R02','R06'],'moved':keys,'train':train,
        'controls':[s for s in names if s.startswith('C')],'other':[s for s in train if s not in keys]}
    use.update({u:[u] for u in names})
    assert len(train)==22 and len(use['controls'])==25
    report={}
    for label,ids in use.items():
        assert all(q in names for q in ids)
        test=np.isin(names,ids)
        assert test.sum()==len(ids)
        cond={}
        for k,sim in y.items():
            obj={}
            for q,base in [('first',0),('again',31)]:
                pair=comparison(y[base][test],sim[test])
                good=test&valid[base]&valid[k]
                obj[q]=dict(total=pair,eligible=comparison(y[base][good],sim[good]),
                    missed=[u for j,u in enumerate(names) if test[j] and not good[j]])
                assert pair['counts'][0]-np.sum(y[base][test]==0)==pair['gained']-pair['lost']
            cond[k]=obj
        report[label]=cond
    for k in levels:
        for t in ('first','again'):
            group=lambda f:report[f][k][t]['total']['matrix']
            np.testing.assert_array_equal(group('all'),group('gears')+group('R08')+group('train')+group('controls'))
            np.testing.assert_array_equal(group('train'),group('moved')+group('other'))
    return value(dict(names=names,rows=rows,proof=proof,levels=list(levels),comparisons=report))


if __name__=='__main__':
    torch.set_num_threads(2)
    gate=BASE/'nudgeEffect120.json'
    assert digest(gate)=='f6da264755e165fa596cfeb2ea1479656d0f7490df375d2fe38c99ac4ba6a545'
    summary=panel(*verify(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:6]),json.loads(gate.read_bytes()))
    summary['proof']['static']=digest(gate)
    with Path(sys.argv[6]).open('x') as f:
        json.dump(summary,f,allow_nan=False,sort_keys=True,separators=(',',':'))
    for key in ('R02','R06','R08','moved','controls','T05'):
        v=summary['comparisons'][key]
        print(key,*[v[k]['first']['total']['counts'] for k in summary['levels']])
