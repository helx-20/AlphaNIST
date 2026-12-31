"""Four 86–88k paths, two test noise levels. Use one draw per bank, task and slot for all twenty contrasts."""
import sys,json
from pathlib import Path
import numpy as np
from probe_stats import intervals
from phase_panel import ENDS,inspect,bound,ARMS,verify,new,compare,batch,SEEDS
import pick_long_panel as base
import pick_scaled_panel as low

SEED=118828
TRIALS=('N87','N88','S88')
PATHS={'WW':'wpick','WR':'phasewr','RW':'phaserw','RR':'mixed'}
ORDER=tuple((t,m) for t in TRIALS for m in PATHS)
EFFECTS=(('WR','WW'),('RW','RR'),('WW','RW'),('WR','RR'))
METRICS=tuple(a+'_'+b for a,b in EFFECTS)+('interaction',)


def contrast(x):
    assert x.shape[-1]==len(ORDER)==12 and np.isfinite(x).all()
    z={q:x[...,j] for j,q in enumerate(ORDER)}
    out={}
    for t in TRIALS:
        for a,b in EFFECTS:
            out[a+'_'+b+'_'+t]=z[t,a]-z[t,b]
        out['interaction_'+t]=-out['WR_WW_'+t]-out['RW_RR_'+t]
    for key in METRICS:
        out[key+'_N']=(out[key+'_N87']+out[key+'_N88'])/2
    assert len(out)==20
    return out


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


def analyze(y,slots,reps=5000):
    assert y.shape==(*slots.shape,len(ORDER)) and slots.shape[:2]==(5,5) and np.isin(y,[0,1,2,3]).all()
    hits=y==0
    counts=np.stack([(y==k).sum((0,2)) for k in range(4)])
    assert np.all(counts.sum(0)==slots.size//5)
    wins={}
    for t in TRIALS:
        for a,b in EFFECTS:
            i,j=ORDER.index((t,a)),ORDER.index((t,b))
            pairs=(4*y[...,j].astype(np.int64)+y[...,i]).transpose(1,0,2).reshape(5,-1)
            cross=np.stack([np.bincount(row,minlength=16) for row in pairs]).reshape(5,4,4)
            assert np.array_equal(cross.sum(1).T,counts[:,:,i])
            assert np.array_equal(cross.sum(2).T,counts[:,:,j])
            wins[f'{a}_{b}_{t}']=cross.tolist()
    point=contrast(counts[0].sum(0)*(100./slots.size))
    boot=contrast(draw_by_task(hits,slots,reps).mean(0))
    results=intervals(point,boot,tuple(point))
    zero=[k for k,v in results['items'].items() if v['joint'] is None]
    assert all(abs(point[k])<1.e-11 and np.max(abs(boot[k]))<1.e-11 for k in zero)
    def sign(k):return results['items'][k+'_N']['direction']
    return dict(**results,zero=zero,draws=reps,trials=slots.size,order=ORDER,counts=counts.tolist(),
                slots=sum(len(np.unique(z)) for r in slots for z in r),seed=SEED,transitions=wins,
                switch_back=sign('WR_WW'),switch_to_priority=sign('RW_RR'),
                retained=(sign('WW_RW')==sign('WR_RR')=='positive'),interaction=sign('interaction'))


def events(root,name,v):
    outcomes=[]
    for seed in SEEDS:
        f=root/'fiveBanks'/str(seed)/(name+'.json')
        rows=json.loads(f.read_bytes())['trials']
        assert all(x['flags']==['abnormal','assembly_contact_force','oob','success','time_out'] for x in rows)
        outcomes.append(batch(np.array([z['outcome'] for z in rows])[...,1]))
    # Each batch is (task, lane). Stack the banks outside those dimensions.
    force=np.stack(outcomes,axis=0).astype(bool)
    assert force.shape==v['safety'].shape==(len(SEEDS),5,4096)
    assert not (force&~v['safety']).any()
    z=np.where(force,1,2*v['safety'].astype(np.int8)+3*v['timeout'].astype(np.int8))
    assert np.array_equal(z==0,v['clean'])
    return z


def run(root):
    files={}
    slots=None
    data={}
    logs={}
    motion={}
    shas=set()
    def load(fn,path,*args):
        doc,v,index=fn(root,*args)
        assert bound(Path(path),files)==json.loads(json.dumps(doc,allow_nan=False))
        if slots is not None:np.testing.assert_array_equal(index,slots)
        return doc,v,index
    for a in ENDS:
        trial,u,slots=load(inspect,f'phasePoint{a}.json',a)
        origin,ref,_=load(base.collect,f'pickLongPoint{a}.json',a)
        if a==88:
            scaled,prev,_=load(low.inspect,'pickScaledPoint88.json',88)
        for m,method in PATHS.items():
            l=m[0] if m[0]==m[1] else {'WR':'X','RW':'Y'}[m]
            for v in ('N' if a==87 else 'NS'):
                t=v+str(a)
                if method in ARMS.values():
                    doc,panel,key=trial,u[l+v],trial['codes'][l+v]
                elif v=='N':
                    doc,panel,key=origin,ref[l],base.label(method,a)
                else:
                    doc,panel,key=scaled,prev[l],scaled['codes'][l]
                d=doc['training'][key]
                assert d['age']==1000*a and d['entropy_on']==1000*(a-86) and not d['entropy_off']
                assert d['dataset']==method
                if v=='S':
                    assert d['sha']==logs[m]['model']['sha']
                data[t,m]=events(root,key,panel)
                shas.add(d['sha'])
                if v=='N' and a==88:
                    f=Path(method.capitalize()+'GrowplainS82U2000.json')
                    r=bound(f,files)
                    assert r['model']['sha']==d['sha'] and r['updates']==2000 and not r['solver_faults']
                    assert r['code']==d['code'] and r['parent']==d['parent'] and r['lr']==d['lr']
                    assert r['method']==method and r['total']['steps']==2097152000 and r['total']['selected']==524288000
                    logs[m]=r
                    motion[m]=dict(initial=r['initial_lr'],final=r['lr'],std4=r['model']['std'][3])
    assert len(shas)==8 and set(data)==set(ORDER)
    for i,j in EFFECTS[:2]:
        q,r=logs[i],logs[j]
        for k in ('initial','first','parent','reference','start','initial_lr','bank','sim'):
            assert q[k]==r[k],(i,j,k)
        compare(q['actions'],r['actions'],82,True,True)
    result=analyze(np.stack([data[k] for k in ORDER],axis=-1),slots)
    assert result['slots']==37530 and result['trials']==102400
    return dict(**result,motion=motion,files=files)


if __name__=='__main__':
    import torch
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
