"""Compare raw no-noise outcomes to archived native results, keeping the same 37,530 strata keys."""
from pathlib import Path
import sys,json,numpy as np,torch
import mean_source as source
from mean_source import STAGES,SEEDS,HERE,CARDS,BANKS,PLANS,digest
from fixed_five import verify,STAMP,TASKS
from five_development import audit,five_log,summary
from global_suite import lanes
from long_panel import indicators
from renew_report import pair
from replica_metric import check_slots
from probe_stats import intervals

SEED=122031


def baseline(t):
    assert t in STAGES
    n=int(t[1:])
    k=(('seven' if n<=100 else 'road') if t[0]=='A' else ('wpick' if n<=86 else 'pickLong'))
    return k+'Point'+str(n)+'.json'


def bound(path,files):
    path=Path(path)
    assert path.name==str(path)
    h=digest(path)
    assert h==digest(HERE/path) and files.setdefault(path.name,h)==h
    return json.loads(path.read_bytes())


def confirm(t,source_pack,trained):
    assert t in STAGES and source_pack['train']==trained and source_pack['n']==9600
    native=source.label(t)
    k=source.key(t)
    assert trained['age']==int(t[1:])*1000 and trained['dataset']==source.ARMS[t[0]]
    assert source_pack['seeds']==list(SEEDS) and list(source_pack['models'])==[k]
    z=source_pack['models'][k]
    assert z['name']==native and z['source']==trained['sha'] and z['sha']!=trained['sha']
    assert z['gpu']==CARDS and z['multiplier']==0 and z['mean_only'] is True
    assert source_pack['probe'][k]['action_std_before_cap']==[0]*8
    return z


def event(lines,k):
    expect=f"MEAN_ACTIONS {k} 1 3000 {PLANS['mean_entry.py']}"
    assert [s for s in lines if s.startswith('MEAN_ACTIONS')]==[expect]
    assert sum(s.startswith('EVAL_DONE ') for s in lines[:lines.index(expect)])==8


def transfer(y,z):
    assert y.shape==z.shape and np.isin(y,[0,1,2]).all() and np.isin(z,[0,1,2]).all()
    a=np.bincount((3*y+z).ravel(),minlength=9).reshape(3,3)
    assert a.sum()==y.size
    return a


def inspect(root,t):
    files={}
    a=bound(baseline(t),files)
    verify(a)
    name,lib=source.native(t)
    k=source.key(t)
    mean=source.endpoint(root,k)
    base,train=lib.source(root,name)
    assert train==a['training'][name]
    assert digest(base)==a['totals'][name]['sha']==train['sha']
    meta=source.metadata(k)
    d=bound(meta,files)
    assert d==json.loads(json.dumps(source.make(root,t,False),allow_nan=False))
    z=confirm(t,d,train)
    assert z['sha']==digest(mean)
    records=[]
    slots=[]
    obs={name:[],k:[]}
    for i,(seed,bank) in enumerate(BANKS.items()):
        folder=root/'fiveBanks'/str(seed)
        assert digest(folder/'bank.pt')==bank and seed==SEEDS[i] and lib.device(name,seed)==CARDS[i]
        x=a['records'][i]
        rec,raw,idx=audit(folder,seed,{name:(name,base),k:(k,mean)})
        assert all(rec[v]==x[v] for v in ('seed','bank','initial','slots'))
        assert rec['models'][name]==x['models'][name]
        log=Path(f'five-{name}-{seed}.log')
        assert digest(log)==x['logs'][name]['log'] and x['logs'][name]['gpu']==CARDS[i]
        assert digest(folder/(name+'-summary.json'))==x['logs'][name]['summary']
        row=rec['models'][k]
        proof=five_log('original',k,seed,row,mean,files[meta.name],folder)
        assert proof['gpu']==CARDS[i] and row['sha']==z['sha']
        event(Path(f'five-{k}-{seed}.log').read_text().splitlines(),k)
        for label in (k,name):
            obs[label].append(lanes(folder/(label+'.json'),rec['models'][label],raw[label]))
        slots.append(idx)
        records.append(dict(**rec,logs={name:x['logs'][name],k:proof}))
    slots=np.stack(slots)
    check_slots(slots)
    order=[name,k]
    out=dict(stage=t,order=order,files=files,tasks=list(TASKS),records=records,training=train,
             manifest=STAMP,slots=37530,trials=102400,totals=summary(records,order),hook=PLANS['mean_entry.py'])
    verify(out)
    assert out['totals'][name]==a['totals'][name]
    y,t1=np.stack(obs[name],axis=1)
    z,t2=np.stack(obs[k],axis=1)
    assert z.shape==y.shape==slots.shape==(5,5,4096)
    out['difference']=delta=pair(indicators(z,t2),indicators(y,t1))
    cross=transfer(y,z)
    bytask=np.stack([transfer(y[:,j],z[:,j]) for j in range(5)])
    assert np.array_equal(bytask.sum(0),cross)
    assert delta['clean']['increases']==cross[1:,0].sum() and delta['clean']['decreases']==cross[0,1:].sum()
    for i,m in enumerate(('clean','safety','timeout')):
        assert delta[m]['net']==cross[:,i].sum()-cross[i].sum()
    out['native_to_mean']=cross.tolist()
    out['tasks_native_to_mean']=bytask.tolist()
    return out,(z==0).astype(int)-(y==0).astype(int),slots


def draw_by_task(matrix,slots,reps):
    """Stratified slot resampling. Each replicate shares all outcomes, methods and ages."""
    assert matrix.ndim==4 and slots.shape==matrix.shape[:-1]
    assert matrix.shape[:2]==(5,5) and np.isin(matrix,[-1,0,1]).all()
    assert slots.dtype.kind in 'iu' and slots.min()>=0 and reps>=100 and reps%100==0
    rng=np.random.default_rng(SEED)
    x=np.zeros((5,reps,matrix.shape[-1]))
    for bank,where in zip(matrix,slots,strict=True):
        for i,(y,key) in enumerate(zip(bank,where,strict=True)):
            unique,inv=np.unique(key,return_inverse=True)
            n=np.bincount(inv)
            sums=np.stack([np.bincount(inv,weights=a) for a in y.T],axis=1)
            for j in range(0,reps,100):
                pick=rng.integers(0,len(n),size=(100,len(n)))
                # Count multiplicities once per block, including slots that never change outcomes.
                copies=np.stack([np.bincount(v,minlength=len(n)) for v in pick]).astype(float)
                denom=copies@n
                assert np.array_equal(denom,n[pick].sum(1))
                x[i,j:j+100]+=(copies@sums)/denom[:,None]
    return x*20.


def analysis(matrix,slots,reps=5000):
    assert matrix.shape==(5,5,4096,len(STAGES)) and slots.shape==matrix.shape[:-1]
    draws=draw_by_task(matrix,slots,reps).mean(0)
    point=dict(zip(STAGES,matrix.mean((0,1,2))*100,strict=True))
    boot=dict(zip(STAGES,draws.T,strict=True))
    report=intervals(point,boot,STAGES)
    assert report['family']==8
    return report


def run(root):
    reports={}
    x=[]
    keys=None
    files={}
    for t in STAGES:
        v,y,c=inspect(root,t)
        assert v==bound('meanPoint122'+t+'.json',files)
        if keys is None:keys=c
        assert np.array_equal(keys,c)
        x.append(y)
        reports[t]=v['native_to_mean']
    info=analysis(np.stack(x,axis=-1),keys)
    return dict(**info,inputs=files,seed=SEED,draws=5000,transfers=reports,order=STAGES)


if __name__=='__main__':
    torch.set_num_threads(2)
    a=sys.argv[2]
    root=Path(sys.argv[1])
    result=run(root) if a=='all' else inspect(root,a)[0]
    print(json.dumps(result,indent=2,allow_nan=False))
