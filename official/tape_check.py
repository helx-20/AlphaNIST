"""Validate source and new trajectories up to a shared stop, never infer an outcome beyond the tape."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
import torch
from tape_replay import BASE,READER,DESIGN,GUARD,EVAL,SHIFTS,digest,SEEDS,LANES,BLOCK,KEYS,INITIAL,COLS,AUX
from case_check import batches
from case_original import classify
from pose_check import metrics,safety
from case_pads import gripper,geometry
from case_card import value

PILOT='d424fad253948b0c96d4a8404d7613d8e2722e1f042379bbe9e4c501362f926f'
SCAN='8f6fa0f01cabf15cbb3558e4987fd0ca9aeacf77741900e12b1962a3dea13eaf'
BLOCKS=(1,8,32,375)
LIMITS=(.1,1.,5.)
END=5


def seq(first,count):
    return np.repeat(first-count.cumsum()+count,count)+np.arange(count.sum())


def omitted_flags(y,n,source):
    nb=len(n)
    assert (n<=source).all() and (n>0).all() and (source<=375).all()
    assert y.shape==(nb,5) and y.dtype==np.bool_
    assert np.array_equal(y[:,4],n==375)
    term=y.any(-1)
    assert (term|(n==source)).all()
    code=np.full(nb,END,dtype=np.int8)
    code[term]=classify(y[term],n[term]) if term.any() else np.empty(0,dtype=np.int8)
    return code


def check(row,q,state,cells,slots,arm):
    y,p,x,a,n,lim,u=[row[k].numpy() for k in ('y','start','path','aux','length','limit','q')]
    assert y.shape==(LANES,6) and y.dtype==np.bool_ and not y[:,0].any()
    assert p.shape==(LANES,len(INITIAL)) and u.shape==(LANES,9) and lim.shape==(LANES,7)
    assert (lim>0).all() and n.shape==(LANES,) and n.dtype==np.int64
    assert x.shape==(n.sum(),len(COLS)) and a.shape==(n.sum(),len(AUX))
    assert all(v.dtype==np.float32 and np.isfinite(v).all() for v in (p,x,a,u,lim))
    code=omitted_flags(y[:,1:],n,q['n'])
    src=state[slots]
    np.testing.assert_array_equal(u,src[:,13:22])
    np.testing.assert_allclose(p[:,9],src[:,20],rtol=0,atol=1.e-7)
    np.testing.assert_allclose(p[:,10:13],src[:,59:62],rtol=0,atol=2.e-5)
    np.testing.assert_allclose(1000*p[:,6:9],gripper(src,cells[slots]%5,arm)[0],rtol=0,atol=.03)
    np.testing.assert_array_equal(lim,q['limit'])
    b=n.cumsum()-n
    np.testing.assert_array_equal(a[:,7:],q['aux'][seq(q['b'],n),7:])
    bit=np.column_stack([(np.abs(a[:,:7])>1).any(1),safety(x,metrics(x))])
    np.testing.assert_array_equal(bit[n.cumsum()-1],y[:,1:5])
    assert bit.any(1).sum()==y[:,1:5].any(1).sum()
    return dict(n=n,b=b,x=x,aux=a,y=y[:,1:],code=code,start=p)


def earliest(hit,n):
    assert len(hit)==n.sum() and hit.dtype==np.bool_
    b=n.cumsum()-n
    j=np.minimum.reduceat(np.where(hit,np.arange(len(hit)),len(hit)),b)
    return np.where(j==len(hit),0,j-b+1).astype(np.int16)


def gap(q,r):
    n=np.minimum(q['n'],r['n'])
    qx,rx=(v['x'][seq(v['b'],n)] for v in (q,r))
    pos=np.linalg.norm(qx[:,:3].astype(float)-rx[:,:3],axis=1)*1000
    force=np.abs(qx[:,7]-rx[:,7])
    init=np.abs(q['start'].astype(float)-r['start'])
    old=q['y']
    start_mm=np.max(init[:,[0,1,2,6,7,8,9,10,11,12]],axis=1)*1000
    eq=((q['n']==r['n'])&(old==r['y']).all(1))
    return dict(exact=eq,n=n,position=earliest(pos>LIMITS[0],n),mm=earliest(pos>LIMITS[1],n),
         force=earliest(force>LIMITS[2],n),initial=start_mm,angle=init[:,3:6].max(1),
         dx=np.maximum.reduceat(pos,n.cumsum()-n),df=np.maximum.reduceat(force,n.cumsum()-n))


def extract(root,lab,phase,ver,gpu):
    assert phase in ('pilot','formal') and len(ver)==1 and ver.islower() and gpu in ('0','1')
    assert digest(BASE/'tapeDesign120.json')==DESIGN and digest(BASE/'guard.py')==GUARD
    assert digest(BASE/'tape_replay.py')==SCAN
    plan=json.loads((BASE/'tapeDesign120.json').read_bytes())
    path=root/'case120tape'/(phase+ver+'.pt')
    h=digest(path)
    name=f'five-tape120{phase}{ver}-8741'
    log=Path(name+'.log')
    lines=log.read_text(errors='replace').splitlines()
    assert lines.count(f'EVAL_VERIFIED {name} {gpu}')==lines.count(f'MECH_FINISH {name} {h}')==1
    a=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    binary=PILOT if phase=='pilot' and ver=='a' else SCAN
    assert (a['collector'],a['design'],a['eval'],a['reader'],a['guard'])==(binary,DESIGN,EVAL,READER,GUARD)
    assert a['phase']==phase and a['flags']==list(KEYS) and a['initial']==list(INITIAL)
    assert a['aux']==list(AUX) and a['cols']==list(COLS)
    assert len(a['rows'])==(3 if phase=='pilot' else 120)
    assert lines.count(f"MECH_SAVED {phase} {len(a['rows'])} {h}")==1
    arm=geometry(lab)[0]
    todo=[]
    groups=[]
    for j,seed in enumerate(SEEDS[:1] if phase=='pilot' else SEEDS):
        src=root/'fiveBanks'/str(seed)/'bank.pt'
        ch=digest(src)
        b=torch.load(src,map_location='cpu',weights_only=True)
        stream=batches(root,seed,'policy')
        for i in range(1 if phase=='pilot' else 8):
            old,q,t=next(stream)
            ref=plan['records'][j*8+i]
            assert t==ref['proof'] and ch==t['bank']
            assert hashlib.sha256(q['aux'][:,7:].copy().tobytes()).hexdigest()==ref['action']
            oy=np.array(old['outcome'],bool)
            on=np.array(old['length'])
            oc=classify(oy,on)
            slots=np.array(old['slots'])
            assert np.array_equal(np.bincount(5*oc+q['code'],minlength=25).reshape(5,5),ref['orig'])
            pack=[q]
            for m,shift in enumerate(SHIFTS):
                row=a['rows'][len(todo)]
                assert (row['block'],row['seed'],row['m'],row['bank'])==(seed,seed+i,m,ch)
                order=np.roll(np.arange(LANES).reshape(-1,BLOCK),shift,axis=1).ravel()
                np.testing.assert_array_equal(row['order'].numpy(),order)
                np.testing.assert_array_equal(row['slots'].numpy(),slots)
                assert np.all(order//BLOCK==np.arange(LANES)//BLOCK)
                assert int((order==np.arange(LANES)).sum())==(0 if m==1 else LANES)
                pack.append(check(row,q,b['state'].numpy(),b['cells'].numpy(),slots,arm))
                todo.append(f"TAPE_BATCH {seed} {i} {m} {len(row['path'])} {row['y'].sum(0).tolist()}")
            w=dict(slot=slots+8192*j,task=np.arange(LANES)//BLOCK,
                old=oc,old_n=on,old_match=(on==q['n'])&(oy==q['y']).all(1))
            for key in ('n','code'):
                w[key]=np.stack([v[key] for v in pack],1)
            w['flags']=np.stack([v['y']@np.array([1,2,4,8,16]) for v in pack],1)
            for x,y in ((0,1),(1,2),(1,3),(0,2),(0,3)):
                for k,v in gap(pack[x],pack[y]).items():
                    w[str(x)+str(y)+k]=v
            groups.append(w)
    assert todo==[s for s in lines if s.startswith('TAPE_BATCH ')]
    meta=dict(phase=phase,source=h,design=DESIGN,gpu=int(gpu),log=digest(log),collector=binary,
              original=READER,shifts=SHIFTS,batches=len(groups),limits=LIMITS)
    return {key:np.concatenate([w[key] for w in groups]) for key in groups[0]},meta


def bins(u):
    v=np.int64(u)
    assert np.all((v>=0)&(v<=375))
    return np.bincount(np.searchsorted([0,*BLOCKS],v),minlength=5)


def tab(z,mask):
    code=z['code'][mask]
    report={str(i):np.bincount(col,minlength=6) for i,col in enumerate(code.T)}
    report.update(n=len(code),slots=len(np.unique(z['slot'][mask])))
    for x,y in ((0,1),(1,2),(1,3),(0,2),(0,3)):
        k=str(x)+str(y)
        same=z[k+'exact'][mask]
        f,g=code[:,x],code[:,y]
        flip=((f==0)&np.isin(g,[1,2,3,4]))|((g==0)&np.isin(f,[1,2,3,4]))
        assert not np.any(flip&same)
        report[k]=dict(eq=same.sum(),flip=flip.sum(),unresolved=((g==END)|(f==END)).sum(),
                       cross=np.bincount(f*6+g,minlength=36).reshape(6,6),
                       early=(z['n'][mask,y]<z['n'][mask,x]).sum())
        for key in ('position','force','mm'):
            u=z[k+key][mask]
            report[k][key]=bins(u)
            report[k][key+'_pre']=int(((u>0)&(u<z[k+'n'][mask])).sum())
            report[k][key+'_on_flips']=bins(u[flip])
        for key in ('initial','angle','dx','df'):
            u=z[k+key][mask]
            report[k][key]=np.quantile(u,[0,.5,.9,.99,1]) if len(u) else []
    return report


def audit(z,meta):
    active=z['old']!=0
    t=z['code'][:,0]
    recorded=t!=0
    n=z['n'][:,0]
    assert len(active)==LANES*meta['batches']
    if meta['phase']=='formal':
        assert (len(active),active.sum(),recorded.sum(),(recorded&active).sum())==(102400,396,410,177)
        assert np.count_nonzero(z['old_match']&active)==156 and n.sum()==4679676
    groups=dict(all=np.ones(len(t),bool),old=active,source=recorded,both=active&recorded,
        old_only=active&~recorded,new_only=recorded&~active,passed=~recorded&~active,
        old_exact=active&z['old_match'],original_same=active&np.isin(z['slot'],z['slot'][~active]))
    for j in range(5):
        groups['task'+str(j)]=(z['task']==j)
        groups['source'+str(j)]=(t==j)
    for a,b in zip([0,*BLOCKS[:-1]],BLOCKS):
        groups['age'+str(b)]=recorded&(n>a)&(n<=b)
        groups['force'+str(b)]=(t==1)&(n>a)&(n<=b)
    panels={k:tab(z,v) for k,v in groups.items()}
    for part in (['both','old_only','new_only','passed'],['task'+str(i) for i in range(5)],
                 ['source'+str(i) for i in range(5)]):
        for k in ('01','12','13','02','03'):
            assert np.array_equal(sum(panels[g][k]['cross'] for g in part),panels['all'][k]['cross'])
    det=[]
    cid=0
    for i in np.flatnonzero(recorded|active):
        cid+=int(active[i])
        det.append(dict(case=cid if active[i] else None,task=z['task'][i],orig=z['old'][i],
            orig_n=z['old_n'][i],matched=z['old_match'][i],tape=z['code'][i],n=z['n'][i],
            flags=z['flags'][i],gap=[[z[k+p][i] for p in ('position','mm','force','dx','df')] for k in ('01','12','13')]))
    meta['rows']=len(active)
    meta['actual_steps']=z['n'].sum(0)
    return value(dict(proof=meta,panels=panels,detail=det))


if __name__=='__main__':
    torch.set_num_threads(2)
    result=audit(*extract(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:6]))
    with Path(sys.argv[6]).open('x') as f:
        json.dump(result,f,allow_nan=False,sort_keys=True,separators=(',',':'))
        f.write('\n')
    for name in ('all','old','source','passed','age1','age8','age32','age375'):
        q=result['panels'][name]
        print(name,q['n'],*[tuple(q[p][j] for j in ('eq','flip','unresolved')) for p in ('01','13','12')])
