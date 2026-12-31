"""One family for the 45 registered contrasts, including the 0.6 endpoint."""
from pathlib import Path
import sys,json
import numpy as np
from probe_stats import intervals
from pick_end_compare import draw_by_task,status
from edge_panel import CODES,AGES,ARMS,label,collect,released
from edge_source import HERE,digest,RECEIPT

SEED=971164
INDEX=(*AGES,'six')
PAIRS=(('N','A'),('L','N'),('L','A'))
TERMS=('success','safety','timeout')
WINDOWS=('early','late','full','change','six')


def contrast(rates):
    assert rates.shape[-3:]==(3,3,5)
    out={}
    for i,name in enumerate(TERMS):
        for left,right in PAIRS:
            a,b=CODES.index(left),CODES.index(right)
            gap=rates[...,i,a,:]-rates[...,i,b,:]
            if i:gap=-gap
            early=gap[...,:2].mean(-1)
            late=gap[...,2:4].mean(-1)
            for window,v in zip(WINDOWS,(early,late,(early+late)/2,late-early,gap[...,4]),strict=True):
                out['_'.join((left,right,name,window))]=v
    assert len(out)==45
    return out


def analyze(y,slots,reps=5000):
    assert slots.ndim==3 and slots.shape[:2]==(5,5)
    assert y.shape==(*slots.shape,3,5) and np.isin(y,[0,1,2]).all()
    x=np.stack([y==v for v in range(3)],axis=-3)
    counts=x.sum((0,2))
    assert counts.shape==(5,3,3,5) and (counts.sum(1)==slots.size//5).all()
    point=contrast(counts.sum(0)*(100./slots.size))
    # One shared resample for all endpoints and columns. Reconstruct timeouts by complement.
    flat=x[...,:2,:,:].reshape(*slots.shape,30)
    samples=draw_by_task(flat,slots,reps,SEED).mean(0).reshape(reps,2,3,5)
    boot=contrast(np.concatenate([samples,100.-samples.sum(1,keepdims=True)],axis=1))
    out=intervals(point,boot,tuple(point))
    assert out['family']==45
    pos={f'{a}_{b}':{k:out['items'][f'{a}_{b}_success_{k}']['direction']=='positive'
                     for k in ('full','late')} for a,b in PAIRS}
    return dict(**out,better={k:v['full'] for k,v in pos.items()},
                sustained={k:v['full'] and v['late'] for k,v in pos.items()},
                seed=SEED,reps=reps,trials=slots.size,slots=int(sum(len(np.unique(x)) for bank in slots for x in bank)),
                codes=CODES,points=INDEX,labels=TERMS,counts=counts.tolist())


def closure(files,m,a,d):
    n=m.capitalize()+'GrowplainS94U4000'
    f=HERE/(n+'.json')
    doc=json.loads(f.read_bytes())
    files[f.name]=digest(f)
    z=d['training'][label(m,a)]
    assert z['receipt']==RECEIPT and z['sha']==doc['model']['sha']
    assert doc['stem']==n and doc['updates']==4000 and doc['solver_faults']==doc['entropy_off']==0
    assert doc['method']=='growplain' and doc['reference']['recovery']==m
    for k in ('code','age','initial','first','changes','parent','entropy_on','lr'):
        assert z[k]==doc[k],(m,k)
    assert z['log']==doc['prefix']
    from edge_build import ARMS as STEPS
    from pick_bracket import compare
    base=json.loads((HERE/'StepwiseGrowplainS94U4000.json').read_bytes())
    align=compare(base['actions'],doc['actions'],94,True,True)
    bill=doc['total']
    a,b,c,s,h=np.asarray(z['training']).T
    np.testing.assert_array_equal(bill['by_task'],np.stack((a,b,b-c,s),1))
    assert doc['ticks']==128000 and bill['steps']==1048576000
    out={k:bill[k] for k in ('steps','completed','failed','safety','timeout')}
    levels=STEPS.get(m,(2,4,8))
    assert [r['seed'] for r in doc['ranks']]==[94,95]
    archives=[r['recovery'] for r in doc['ranks']]
    for r in archives:
        assert r['adaptive'] and 0<=r['error']<1.e-4
        if m!='stepwise':assert r['levels']==list(levels)
    def total(k):return np.sum([x[k] for x in archives],axis=0)
    outcomes=total('by_lead')
    assert outcomes.shape==(len(levels),3) and np.all(outcomes.sum(1)>0)
    np.testing.assert_array_equal(outcomes.sum(0),total('per_group')[2,:,2:].sum(0))
    votes=total('decisions')
    assert votes.shape==(len(levels),2,2)
    assert np.all(votes.sum(2)<=np.column_stack((outcomes[:,0],outcomes[:,1:].sum(1))))
    assert outcomes.sum()<=total('played')<=total('assigned').sum()
    out.update(levels=levels,outcomes=outcomes.tolist(),decisions=votes.tolist(),
               entered=int(total('played')),error=max(x['error'] for x in archives),aligned=align)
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
        f=Path(f'edgePoint{a}.json')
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
        if a==116:
            for c,m in zip(CODES,ARMS,strict=True):
                table[c]=closure(files,m,a,d)
    assert len(models)==12
    result=analyze(np.stack(y,axis=-1),slots)
    assert (result['trials'],result['slots'])==(102400,37530)
    return dict(**result,files=files,training=table,require_independent_confirmation=targets)


if __name__=='__main__':
    import torch
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
