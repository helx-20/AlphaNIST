"""Reconcile each reset, both actions, position, target, velocity, force and ending against the source."""
from pathlib import Path
import hashlib,sys,json
import numpy as np
import torch
from case_card import value
from reset_probe import (EASE,BASE,READER,GUARD,CONTROL,MODEL,DESIGN,KEYS,INITIAL,COLS,AUX,NAMES,
                         PIN,LANES,BLOCK,scheduled,source,order,digest)
from case_pads import geometry,gripper
from pose_check import safety,metrics
from guard import execute,limits

SCAN='8444d30e93d154e20ed2806f09d644dc9661d24538e52c98338cd10433c549ac'
TYPES=('relative','target','warm','seed_action')
PAIRS=((0,2),(0,1),(2,1),(0,3),(2,3),(1,4),(3,4))


def arrays(x,k):
    v=x[k].numpy()
    assert v.ndim==2 and len(v)==LANES and v.dtype==np.float32 and np.isfinite(v).all()
    return v


def step(raw,u,cmd,st,target,cap):
    p,x,m,lim=(arrays(raw,k) for k in ('start','post','aux','limit'))
    y=raw['y'].numpy()
    assert y.shape==(LANES,6) and y.dtype==np.bool_ and not y[:,[0,5]].any()
    assert lim.shape==(LANES,7) and (lim>0).all() and p.shape==(LANES,13) and x.shape==(LANES,21)
    assert np.array_equal(lim,target)
    np.testing.assert_array_equal(m[:,7:],cmd.numpy())
    assert torch.equal(cmd,execute(cmd,cap))
    np.testing.assert_allclose(p[:,10:13],st[:,59:62],atol=2.e-5,rtol=0)
    np.testing.assert_allclose(p[:,9],st[:,20:22].mean(1),atol=1.e-7,rtol=0)
    np.testing.assert_allclose(p[:,6:9]*1000,u,atol=.03,rtol=0)
    np.testing.assert_array_equal(safety(x,metrics(x)),y[:,2:5])
    np.testing.assert_array_equal((np.abs(m[:,:7])>1).any(1),y[:,1])
    return dict(post=x,speed=m[:,:7],start=p,y=y)


def snapshot(row,st):
    assert set(row)==set(TYPES)
    v={k:arrays(row,k) for k in TYPES}
    assert v['target'].shape[1]==9 and v['warm'].shape[1]>0 and v['seed_action'].shape[1]==8
    rel=v['relative']
    assert rel.shape==(LANES,72)
    np.testing.assert_array_equal(rel[:,13:31],st[:,13:31])
    np.testing.assert_array_equal(rel[:,[44,58]],st[:,[44,58]])
    pos=np.array([s+t for s in (0,31,45,59) for t in range(3)])
    np.testing.assert_allclose(rel[:,pos],st[:,pos],atol=2.e-5,rtol=0)
    return v


def inspect(root,lab,phase,ver,gpu):
    assert phase in ('pilot','formal') and len(ver)==1 and ver.islower() and gpu in ('0','1')
    assert digest(BASE/'reset_probe.py')==SCAN and digest(BASE/'ease_replay.py')==EASE
    assert digest(BASE/'envelope_replay.py')==CONTROL and digest(BASE/'guard.py')==GUARD
    p=root/'case120reset'/(phase+ver+'.pt')
    stem=f'five-reset120{phase}{ver}-8741'
    log=Path(stem+'.log')
    lines=log.read_text(errors='replace').splitlines()
    with p.open('rb') as f:
        h=hashlib.file_digest(f,'sha256').hexdigest()
    n=5*scheduled(phase)
    for event in [f'EVAL_VERIFIED {stem} {gpu}',f'MECH_FINISH {stem} {h}',f'MECH_SAVED {phase} {n} {h}']:
        assert lines.count(event)==1
    a=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
    assert a['collector']==SCAN and a['model']==MODEL and a['geom']==PIN
    assert (a['ease'],a['reader'],a['guard'],a['design'],a['control'])==(EASE,READER,GUARD,DESIGN,CONTROL)
    assert a['names']==list(NAMES) and a['flags']==list(KEYS) and a['initial']==list(INITIAL)
    assert a['cols']==list(COLS) and a['aux']==list(AUX) and a['phase']==phase and len(a['rows'])==n
    assert lines.count(f"RESET_MODE {a['mode']}")==1
    cap=limits('cpu',.9)
    gl=geometry(lab)[0]
    allrows=[]
    calls=[]
    target=arrays(a['rows'][0]['row'],'limit')
    for j,(b,sig,seed,i,src,commands,ref) in enumerate(source(root,phase)):
        assert ref==a['source']
        st=b['state'][src].numpy()
        t=b['cells'][src].numpy()%5
        np.testing.assert_array_equal(t,np.arange(LANES)//BLOCK)
        hand=gripper(st,t,gl)[0]
        r={}
        for k in order(j):
            w=a['rows'][len(calls)]
            assert (w['j'],w['base'],w['seed'],w['k'],w['bank'])==(j,seed,seed+i,k,sig)
            assert torch.equal(w['slots'],src)
            before=commands.clone()
            if k in (1,4):
                before[:,:7]=0.
            first=step(w['prep'],hand,before,st,target,cap)
            now=step(w['row'],hand,commands,st,target,cap)
            begin=snapshot(w['after_one'],st)
            pre=snapshot(w['measured'],st)
            if k<3:
                assert all(np.array_equal(pre[q],begin[q]) for q in TYPES)
            r[k]=dict(**pre,**now,prior=first['y'].any(1),task=t,
                      **{'again_'+q:(begin[q]!=pre[q]).any(1) for q in TYPES})
            calls.append(f"RESET_BATCH {j} {seed} {i} {k} {LANES} {now['y'].sum(0).tolist()}")
        allrows.append(r)
    assert len(calls)==n and calls==[l for l in lines if l.startswith('RESET_BATCH ')]
    rows={i:{k:np.concatenate([b[i][k] for b in allrows]) for k in allrows[0][i]} for i in range(5)}
    return rows,dict(phase=phase,device=int(gpu),backend_mode=a['mode'],log=digest(log),archive=h,eval=a['eval'],
                     collector=SCAN,ease=a['source'],design=DESIGN,model=MODEL,pipeline=EASE,shape=PIN,n=n)


def table(a,b):
    z={}
    for k in (*TYPES,'start'):
        x=a[k]
        y=b[k]
        z[k]=(x!=y).any(1)
    post=a['post'].astype(float)-b['post']
    pos=np.linalg.norm(post[:,:3],axis=1)*1000
    arm=np.linalg.norm(post[:,18:21],axis=1)*1000
    force=np.abs(post[:,7])
    f=a['y'][:,2]
    g=b['y'][:,2]
    assert np.array_equal(f,a['post'][:,7]>50) and np.array_equal(g,b['post'][:,7]>50)
    z.update(prior_same=a['prior']==b['prior'],neither=~a['prior']&~b['prior'],
             equal=~np.logical_or.reduce(list(z.values())),
             one=f,two=g,flip=f^g,
             position=pos>.01,large=pos>1,hand=arm>.01,loading=force>5,extreme=force>50,
             state=(post!=0).any(1)|(a['speed']!=b['speed']).any(1),
             any_flag=(a['y']!=b['y']).any(1),position_mm=pos,force_N=force)
    assert not np.any(z['flip']&~z['any_flag']) and not np.any(z['flip']&~z['state'])
    return z


def total(z,use):
    out={k:v[use].sum() for k,v in z.items() if v.dtype==np.bool_}
    out['n']=use.sum()
    for k in ('position_mm','force_N'):
        v=z[k][use]
        out[k]=[np.quantile(v,q) for q in (.5,.95,.999,1)] if len(v) else None
    out['flip_rise']=(~z['one'][use]&z['two'][use]).sum()
    out['flip_fall']=(z['one'][use]&~z['two'][use]).sum()
    assert out['two']-out['one']==out['flip_rise']-out['flip_fall']
    assert out['flip']==out['flip_rise']+out['flip_fall']
    return out


def report(rows,proof):
    teams={}
    for i,r in rows.items():
        teams[i]=dict(n=len(r['y']),counts=r['y'].sum(0),prior=r['prior'].sum(),
                      again={k:r['again_'+k].sum() for k in TYPES},
                      warm=(r['warm']!=0).any(1).sum(),warm_max=np.abs(r['warm']).max(),
                      nonzero=(r['seed_action']!=0).any(1).sum(),
                      target_mismatch=(r['relative'][:,13:22]!=r['target']).any(1).sum(),
                      target_max=np.abs(r['relative'][:,13:22]-r['target']).max())
    pairs={}
    for i,j in PAIRS:
        a,b=rows[i],rows[j]
        z=table(a,b)
        masks={'all':np.ones(len(z['one']),bool),'equal':z['equal'],'other':~z['equal'],
               'live':z['neither'],'equal_live':z['neither']&z['equal'],
               **{f't{k}':a['task']==k for k in range(5)}}
        v={k:total(z,m) for k,m in masks.items()}
        for k in v['all']:
            if k not in ['position_mm','force_N']:
                assert v['all'][k]==v['equal'][k]+v['other'][k]==sum(v[f't{t}'][k] for t in range(5))
        assert v['all']['one']==teams[i]['counts'][2] and v['all']['two']==teams[j]['counts'][2]
        pairs[str(i)+str(j)]=v
    return value(dict(proof=proof,pairs=pairs,teams={str(i):r for i,r in teams.items()}))


if __name__=='__main__':
    torch.set_num_threads(2)
    v=report(*inspect(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:6]))
    with Path(sys.argv[6]).open('x') as f:
        json.dump(v,f,sort_keys=True,separators=(',',':'),allow_nan=False)
        f.write('\n')
    print(v['proof']['backend_mode'],v['teams']['0'])
    for key,s in v['pairs'].items():
        print(key,[s['all'][q] for q in ('relative','warm','seed_action','target','equal','position','loading','flip')],
              [s['equal'][q] for q in ('large','extreme','flip')])
