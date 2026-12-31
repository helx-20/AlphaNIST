"""One family for the 45 registered contrasts, including the 0.6 endpoint."""
from pathlib import Path
import sys,json
import numpy as np
from probe_stats import intervals
from pick_end_compare import draw_by_task,status
from bend_panel import CODES,AGES,ARMS,label,collect,released
from bend_source import HERE,digest,RECEIPT

SEED=971161
INDEX=(*AGES,'six')
PAIRS=(('W','R'),('W','A'),('R','A'))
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
    gate={k:all(out['items'][f'W_{m}_success_{k}']['direction']=='positive' for m in ('R','A'))
          for k in ('full','late')}
    return dict(**out,better=gate['full'],sustained=gate['full'] and gate['late'],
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
    assert doc['method']==('growplain' if m=='stepwise' else m)
    for k in ('code','age','initial','first','changes','parent','entropy_on','lr'):
        assert z[k]==doc[k],(m,k)
    assert z['log']==doc['prefix']
    factor=1 if m=='stepwise' else 4
    bill=doc['total']
    a,b,c,s,h=np.asarray(z['training']).T
    np.testing.assert_array_equal(bill['by_task'],np.stack((a,b,b-c,s),1))
    if factor==4:assert z['training']==doc['training']
    assert doc['ticks']==128000*factor and bill['steps']==factor*1048576000
    out={k:bill[k] for k in ('steps','completed','failed','safety','timeout')}
    if factor==4:
        assert bill['selected']==1048576000 and [r['seed'] for r in doc['ranks']]==[94,95]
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
        f=Path(f'bendPoint{a}.json')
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
