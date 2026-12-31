"""Compare fresh processes. No inference from changed timesteps or a different draw."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import torch
from solve_probe import PINS,ENGINE,MODES,MODEL,BASE,BLOCK,LANES,KEYS,INITIAL,COLS,AUX,digest,scheduled
from ease_check import verify_material,per_mode,geometry,batches,SEEDS
from case_card import value
from case_original import classify
from tape_check import seq,earliest

CAPTURE='2502a542fdea6f1c860db6ea82bb42f8b1f2cb29b3f0f0dae234b0935f491fb5'
CHECK='8a03fccaa6d0f367659a7144d580f39c67fa81203db7aabe56bde6ff54270309'


def sig(x):
    return hashlib.sha256(x.numpy().tobytes()).hexdigest()


def pick(root,phase,arm,rep,ver,gpu):
    key=phase+arm+rep+ver
    log=Path(f'five-solve120{key}-8741.log')
    file=root/'case120solve'/(key+'.pt')
    name=log.stem
    lines=log.read_text(errors='replace').splitlines()
    with file.open('rb') as h:
        checksum=hashlib.file_digest(h,'sha256').hexdigest()
    for line in [f'EVAL_VERIFIED {name} {gpu}',f'MECH_FINISH {name} {checksum}',
                 f'MECH_SAVED {phase} {scheduled(phase)} {checksum}']:
        assert lines.count(line)==1
    w=torch.load(file,mmap=True,map_location='cpu',weights_only=True)
    assert w['collector']==CAPTURE and w['model']==MODEL and w['pins']==PINS
    assert [w[x] for x in ('phase','arm','rep','ver')]==[phase,arm,rep,ver]
    assert [w[x] for x in ('initial','flags','cols','aux')]==list(map(list,(INITIAL,KEYS,COLS,AUX)))
    assert len(w['rows'])==scheduled(phase)
    eng=w['engine']
    assert eng['engine']==ENGINE and MODES[arm]==(eng['solver'],eng['skip'])
    assert eng['sort'] is False and (eng['capacity'],eng['rigid'])==(90000000,5000000)
    assert [x for x in lines if x.startswith('SOLVE_CONTACTS ')]==['SOLVE_CONTACTS 5000000 90000000 0']*2
    assert len([x for x in lines if x.startswith('SOLVE_ENGINE ')])==2
    bit=eng['bit']
    assert bit>0 and bit&(bit-1)==0 and len(eng['mask'])==2
    assert all(bool(m&bit)==eng['skip'] for m in eng['mask'])
    expected=[]
    for j,r in enumerate(w['rows']):
        b=SEEDS[j//8]
        expected.append(f"SOLVE_BATCH {j} {b} {j%8} {len(r['path'])} {r['y'].sum(0).tolist()}")
    assert [s for s in lines if s.startswith('SOLVE_BATCH ')]==expected
    assert len(set(s for s in lines if s.startswith('SOLVE_ENGINE ')))==1
    return w['rows'],dict(source=checksum,log=digest(log),engine=eng)

ORIGINAL={'pilot':'5726fc2c5661f38fcd9c4941e5e64b046843a5d35ac6cd7bdcd3046678bfdb49',
          'formal':'ec264e1e9e57cd67836fc7744ab6ed16837d3ace0b816b7397926fa791d39dc3'}


def compare(a,b):
    for k in ('bound','slots','q','limit','friction','scale'):
        assert torch.equal(a[k],b[k])
    for k in ('bank','draw','block','seed','j','noise'):
        assert a[k]==b[k]
    x,y=a['length'].numpy(),b['length'].numpy()
    n=np.minimum(x,y)
    assert n.min()>0 and n.max()<=375
    ix,iy=seq(x.cumsum()-x,n),seq(y.cumsum()-y,n)
    def fields(k):
        return a[k].numpy()[ix],b[k].numpy()[iy]
    assert np.array_equal(*fields('eps'))
    def differs(u,v):
        return (u!=v).any(1)
    def verdict(v):
        return classify(v['y'].numpy()[:,1:],v['length'].numpy()).astype(int)
    u,v=verdict(a),verdict(b)
    assert u.shape==v.shape==x.shape==y.shape
    p,q=fields('path')
    g,h=fields('aux')
    z,w=fields('mu')
    idx=n.cumsum()-n
    start=a['start'].numpy()
    t=b['start'].numpy()
    assert p.shape==q.shape==(n.sum(),21) and h.shape==g.shape==(n.sum(),15)
    same=~differs(a['raw'].numpy(),b['raw'].numpy())
    first=earliest(differs(g[:,7:],h[:,7:]),n)
    assert np.array_equal(first==1,~same)
    force=p[:,7]!=q[:,7]
    pose=differs(p,q)
    joints=differs(g[:,:7],h[:,:7])
    sensor=earliest(pose|joints,n)
    ff=earliest(force,n)
    mu=earliest(differs(z,w),n)
    event=differs(a['y'].numpy(),b['y'].numpy())|(x!=y)
    assert not np.any(event&(sensor==0))
    common=np.where((first>0)&((sensor==0)|(first<=sensor)),first,sensor)
    assert (common>=0).all() and (common<=n).all()
    def last(xx,d):
        return np.maximum.reduceat(xx,d.cumsum()-d)
    pa,pb=last(a['path'].numpy()[:,7],x),last(b['path'].numpy()[:,7],y)
    return dict(n=n,u=u,v=v,flag=event,time=x!=y,initial=differs(start,t),flip=(u==0)^(v==0),
                sensor=sensor,command=first,mean=mu,force=ff,early=common,first_joint=earliest(joints,n),
                large=earliest(np.abs(p[:,7]-q[:,7])>5,n),peak1=pa,peak2=pb,
                pose=earliest(differs(np.delete(p,7,axis=1),np.delete(q,7,axis=1)),n),
                first_force=force[idx],task=np.arange(len(n))//BLOCK,ending=(u!=v)&(u!=0)&(v!=0))


def binning(x):
    # 0, 1, 2-8, 9-32, 33-128, 129+
    return np.bincount(np.digitize(x,[1,2,9,33,129]),minlength=6)


def reduce_pair(p,mask):
    z={k:v[mask] for k,v in p.items()}
    n=mask.sum()
    u,v=z['u'],z['v']
    t=np.bincount(5*u+v,minlength=25).reshape(5,5)
    d,m=z['sensor'],z['command']
    same=(d==0)&(m==0)
    prior=(d>0)&((m==0)|(d<m))
    ahead=(m>0)&((d==0)|(m<=d))
    assert (same.astype(int)+prior+ahead==1).all()
    assert (t[1:,0].sum()+t[0,1:].sum())==z['flip'].sum()
    assert (z['early']==0).sum()==same.sum()
    cap=[z['peak1'],z['peak2']]
    assert np.array_equal(cap[0]>50,u==1) and np.array_equal(cap[1]>50,v==1)
    bins={k:binning(z[k]) for k in ['early','sensor','mean','command','force','large','pose','first_joint']}
    assert all(v.sum()==n for v in bins.values())
    return dict(n=n,shared=z['n'].sum(),table=t,changes=z['flag'].sum(),both=t[1:,1:].sum(),
                flip=z['flip'].sum(),duration=z['time'].sum(),type=z['ending'].sum(),same=same.sum(),
                before=prior.sum(),action=ahead.sum(),bins=bins,initial=z['initial'].sum(),
                pose_diff=(z['pose']>0).sum(),first_force=z['first_force'].sum(),force=(z['force']>0).sum(),
                large=(z['large']>0).sum(),peak=[[int((x>5).sum()),int((x>50).sum()),float(x.max(initial=0))] for x in cap])


def pairwise(x,y):
    assert x.dtype==y.dtype==bool and x.shape==y.shape and x.ndim==1
    t=np.bincount(x*2+y,minlength=4).reshape(2,2)
    assert t[1,0]-t[0,1]==x.sum()-y.sum()
    return dict(old=x.sum(),new=y.sum(),both=t[1,1],fixed=t[1,0],added=t[0,1],delta=y.sum()-x.sum())


def summary(pairs):
    data={}
    compare_groups={}
    for k,p in pairs.items():
        use=np.ones(len(p['u']),bool)
        m=reduce_pair(p,use)
        m['flips']=reduce_pair(p,p['flip'])
        m['tasks']=[reduce_pair(p,p['task']==i) for i in range(5)]
        for label in ['n','flip','same','before','action','large','both']:
            assert m[label]==sum(x[label] for x in m['tasks'])
        data[k]=m
    for r,s in [('n','s'),('s','d'),('n','d')]:
        x,y=pairs[r],pairs[s]
        compare_groups[s+'_'+r]={a:pairwise(x[a]!=0,y[a]!=0) for a in
                                 ('flip','time','early','sensor','command','force','large','initial')}
    return data,compare_groups

def engine_checks(records):
    assert len(records)==6
    for k in MODES:
        assert records[k+'1']['engine']==records[k+'2']['engine']
    a,b,c=(records[k+'1']['engine'] for k in MODES)
    assert a['bit']==b['bit']==c['bit'] and a['mode']==b['mode']!=c['mode']
    assert [x|a['bit'] for x in a['mask']]==b['mask']==c['mask']


def run(root,lab,phase,ver,gpu):
    assert phase in ORIGINAL and len(ver)==1 and ver.islower() and gpu in ('0','1')
    assert digest(BASE/'solve_probe.py')==CAPTURE and digest(BASE/'ease_check.py')==CHECK
    assert all(digest(BASE/k)==v for k,v in PINS.items())
    old_file=BASE/f'ease120{phase}.json'
    assert digest(old_file)==ORIGINAL[phase]
    history=json.loads(old_file.read_bytes())['proof']
    assert history['phase']==phase and history['model']==MODEL and history['batches']==scheduled(phase)
    rows={}
    records={}
    for arm in MODES:
        for rep in '12':
            k=arm+rep
            rows[k],records[k]=pick(root,phase,arm,rep,ver,gpu)
    engine_checks(records)
    batches_meta=[]
    geometry_ref=geometry(lab)[0]
    store={k:[] for k in MODES}
    for j,ref in enumerate(history['keys']):
        seed=SEEDS[j//8]
        i=j%8
        if i==0:
            bank=root/'fiveBanks'/str(seed)/'bank.pt'
            bank_sig=digest(bank)
            src=torch.load(bank,weights_only=True,map_location='cpu')
            originals=batches(root,seed,'policy')
        old,baseline,proof=next(originals)
        slots=np.asarray(old['slots'])
        task=src['cells'].numpy()[slots]%5
        state=src['state'].numpy()[slots]
        assert np.array_equal(task,np.arange(LANES)//BLOCK)
        assert bank_sig==ref['bank']==proof['bank'] and ref['reference']==proof['record']
        first={}
        init={}
        for key,group in rows.items():
            r=group[j]
            assert (r['block'],r['seed'],r['j'],r['bank'])==(seed,seed+i,j,bank_sig)
            assert np.array_equal(slots,r['slots'].numpy())
            assert (r['draw'],r['noise'])==(ref['draw'],ref['noise'])
            assert torch.equal(r['scale'],rows['n1'][0]['scale']) and sig(r['friction'])==ref['friction']
            verify_material(r['friction'])
            per_mode(r,0,state,task,baseline,geometry_ref)
            first[key]=sig(r['raw'])
            init[key]=r['initial']
        for arm in MODES:
            store[arm].append(compare(rows[arm+'1'][j],rows[arm+'2'][j]))
        batches_meta.append(dict(j=j,initial=init,first=first,source=ref))
    result={}
    for arm,tables in store.items():
        rec={k:np.concatenate([v[k] for v in tables]) for k in tables[0]}
        result[arm]=rec
        assert len(rec['u'])==scheduled(phase)*LANES
    main,effect=summary(result)
    for arm in MODES:
        a,b=arm+'1',arm+'2'
        x=main[arm]
        x['initial_obs_change']=sum(m['initial'][a]!=m['initial'][b] for m in batches_meta)
        x['first_change']=sum(m['first'][a]!=m['first'][b] for m in batches_meta)
        x['earlier_same']=[sum(m['first'][r]==m['source']['first'] for m in batches_meta) for r in (a,b)]
        for j,c in enumerate(store[arm]):
            if batches_meta[j]['first'][a]==batches_meta[j]['first'][b]:
                assert not (c['command']==1).any()
        assert sum(x['bins']['command'][1:])<=x['n']
    return value(dict(phase=phase,gpu=int(gpu),version=ver,collector=CAPTURE,review=digest(Path(__file__)),
                      checks=CHECK,prior=ORIGINAL[phase],inputs=PINS,model=MODEL,records=records,
                      batches=batches_meta,panels=main,effect=effect))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:]),sort_keys=True,
                     separators=(',',':'),allow_nan=False))
