"""One family for the 30 registered contrasts, including the 0.6 endpoint."""
from pathlib import Path
import sys,json
import numpy as np
from probe_stats import intervals
from pick_end_compare import draw_by_task,status
from caprun_panel import CODES,AGES,ARMS,label,collect,released
from caprun_source import HERE,digest,RECEIPT

SEED=971143
INDEX=(*AGES,'six')
PAIRS=(('L','R'),('U','R'),('L','W'),('U','W'),('U','L'))
TERMS=('success','safety','timeout')
WINDOWS=('113','114','full','six')


def contrast(rates):
    assert rates.shape[-3:]==(3,4,3) and tuple(CODES)==('R','W','L','U')
    out={}
    for i,name in enumerate(TERMS):
        for left,right in PAIRS:
            compare=rates[...,i,CODES.index(right),:]
            gap=rates[...,i,CODES.index(left),:]-compare
            if i:gap=-gap
            out['_'.join((left,right,name,'full'))]=gap[...,:2].mean(-1)
            if i==0:
                for j,w in enumerate(('113','114','six')):
                    out['_'.join((left,right,name,w))]=gap[...,j]
    assert len(out)==30
    return out


def analyze(y,slots,reps=5000):
    assert slots.ndim==3 and slots.shape[:2]==(5,5)
    assert y.shape==(*slots.shape,4,3) and np.isin(y,[0,1,2]).all()
    x=np.stack([y==v for v in range(3)],axis=-3)
    counts=x.sum((0,2))
    assert counts.shape==(5,3,4,3) and (counts.sum(1)==slots.size//5).all()
    point=contrast(counts.sum(0)*(100./slots.size))
    # One shared resample for all endpoints and columns. Reconstruct timeouts by complement.
    flat=x[...,:2,:,:].reshape(*slots.shape,24)
    samples=draw_by_task(flat,slots,reps,SEED).mean(0).reshape(reps,2,4,3)
    boot=contrast(np.concatenate([samples,100.-samples.sum(1,keepdims=True)],axis=1))
    out=intervals(point,boot,tuple(point))
    assert out['family']==30
    def higher(a,b):
        return out['items'][f'{a}_{b}_success_full']['direction']=='positive'
    return dict(**out,lower=all(higher('L',m) for m in 'RW'),upper=all(higher('U',m) for m in 'RW'),
                seed=SEED,reps=reps,trials=slots.size,slots=int(sum(len(np.unique(x)) for bank in slots for x in bank)),
                codes=CODES,points=INDEX,labels=TERMS,counts=counts.tolist())


def closure(files,m,a,d):
    assert a==114 and m in ARMS
    if m in ('bendr','bendw'):
        for i in AGES:
            f=Path(f'bendPoint{i}.json')
            previous=released(f)
            files[f.name]=digest(f)
            current=released(Path(f'caprunPoint{i}.json'))
            assert current['control_file']==files[f.name]
            n=label(m,i)
            assert previous['training'][n]==current['training'][n]
        z=d['training'][label(m,a)]
        assert z['receipt']==RECEIPT and z['entropy_on']==2000 and z['entropy_off']==0
        steps,done,clean,safety,_=map(int,np.asarray(z['training']).sum(0))
        assert steps==2097152000 and done-clean>=safety>=0
        return dict(steps=steps,completed=done,failed=done-clean,safety=safety,timeout=done-clean-safety,
                    selected=steps//4)
    n=m.capitalize()+'GrowplainS94U2000'
    f=HERE/(n+'.json')
    doc=json.loads(f.read_bytes())
    files[f.name]=digest(f)
    z=d['training'][label(m,a)]
    assert z['receipt']==RECEIPT and z['sha']==doc['model']['sha']
    assert doc['stem']==n and doc['updates']==2000 and doc['solver_faults']==doc['entropy_off']==0
    assert doc['method']==m
    for k in ('code','age','initial','first','changes','parent','entropy_on','lr'):
        assert z[k]==doc[k],(m,k)
    assert z['log']==doc['prefix']
    bill=doc['total']
    a,b,c,s,h=np.asarray(z['training']).T
    np.testing.assert_array_equal(bill['by_task'],np.stack((a,b,b-c,s),1))
    assert z['training']==doc['training']
    assert doc['ticks']==256000 and bill['steps']==2097152000
    out={k:bill[k] for k in ('steps','completed','failed','safety','timeout')}
    assert bill['selected']==524288000 and [r['seed'] for r in doc['ranks']]==[94,95]
    assert len(doc['rng_base']['changes'])==2 and doc['rng_base']['ordinary']==digest(HERE/'StepwiseGrowplainS94U4000.json')
    sums=np.sum([x['crossed'] for x in doc['ranks']],axis=0)
    assert sums.shape==(2,2,3) and sums[0,:,0].sum()==bill['selected']
    assert sums[0,:,1].sum()==bill['selected_failures']
    assert sums.sum((0,1)).tolist()==[bill[k] for k in ('steps','failed','safety')]
    out.update(selected=bill['selected'],selected_failures=bill['selected_failures'],crossed=sums.tolist(),
               q_min=min(r['q_min'] for r in doc['ranks']),q_max=max(r['q_max'] for r in doc['ranks']),
               weight_max=max(r['max_weight'] for r in doc['ranks']),
               mean_ess=sum(r['mean_ess'] for r in doc['ranks'])/2)
    return out


def run(root):
    files={}
    y=[]
    initial=None
    slots=None
    table={}
    models=set()
    targets=[]
    for a in INDEX:
        f=Path(f'caprunPoint{a}.json')
        old=released(f)
        d,v,key=collect(root,a)
        assert json.loads(json.dumps(d,allow_nan=False))==old
        files[f.name]=digest(f)
        if slots is None: slots=key
        np.testing.assert_array_equal(key,slots)
        assert key.shape==(5,5,4096)
        y.append(np.stack([status(v[c]) for c in CODES],axis=-1))
        targets.extend([[c,a] for c in CODES if d['target'][c]])
        if a=='six':continue
        t=list(d['training'].values())
        cols=[[j[k] for k in ('parent','code','initial','first','pilot','receipt','dataset')] for j in t]
        if initial is None:initial=cols
        assert initial==cols
        models.update(x['sha'] for x in t)
        if a==114:
            for c,m in zip(CODES,ARMS,strict=True):
                table[c]=closure(files,m,a,d)
    assert len(models)==8
    result=analyze(np.stack(y,axis=-1),slots)
    assert (result['trials'],result['slots'])==(102400,37530)
    return dict(**result,files=files,training=table,require_independent_confirmation=targets)


if __name__=='__main__':
    import torch
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
