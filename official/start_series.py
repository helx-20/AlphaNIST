"""Replay 53k and 54k on the same five banks as the 55k, 57k, 59k panel."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from development_pairs import estimate
from five_banks import BASE,OFFICIAL,OLD,locate,source
from five_development import five_log,run as five
from fixed_five import SEEDS,STAMP,TASKS,verify
from long_panel import ARMS,AGES,indicators,read,read_lanes
from refresh_training import NAMES
from search_scoring import audit,batch
from search_training import pair
from slowdown import outcomes,transition
from state_risk import digest


SHARED='53e86be4fadd63642dab1e93e2fd7823315331d0f2b8e59f90ea44838c6eace4'
FIRST={'plain':'plain54','fixed':'split54','fresh':'split54','adaptive':'adaptive54'}
SHAS={'base53':BASE,'plain54':OLD,'split54':SHARED,'adaptive54':OFFICIAL}


def extract(raw,seed,archive,slots,key,model,alias):
    """Require the same bank, lanes, initial states and table slots as the control."""
    report,binary,indices=audit(raw,seed,{alias:(key,model)})
    detail=report.pop('models')[alias]
    assert report==archive and np.array_equal(indices,slots)
    assert detail['sha']==SHAS[alias]
    path=raw/(key+'.json')
    records=json.loads(path.read_bytes())['trials']
    assert digest(path)==detail['record']
    assert all(x['task']==[x['names'].index(s) for s in TASKS for _ in range(512)] for x in records)
    length=np.array([x['length'] for x in records])
    y,_=outcomes(np.array([x['outcome'] for x in records]),length)
    y,t=batch(y),batch(length)
    assert np.array_equal(y==0,binary[alias])
    for i,k in enumerate(('by_task','safety','timeout')):
        assert (y==i).sum(1).tolist()==detail[k]
    assert ((y==0)&(t<=100)).sum(1).tolist()==detail['completed_by']['100']
    return np.stack((y,t)),detail


def starting(root,with_split=True):
    path=Path('officialFive.json')
    d=json.loads(path.read_bytes())
    archive=verify(d)
    assert d==five(root,55)
    raw,sl=read_lanes(root,[d])
    epochs={'plain54':raw['ordinary'],'adaptive54':raw['official']}
    for key,name in [('ordinary','plain54'),('official','adaptive54')]:
        assert d['totals'][key]['sha']==SHAS[name]
    start=Path(Path('stable.path').read_text().strip())
    assert start.name=='model_53000.pt' and digest(start)==BASE
    audits={'control':digest(path),'base53':[]}
    base=[]
    split=[]
    if with_split:
        model,sha,log=locate('original','mean')
        assert sha==SHARED
        stem=source('mean')[0]
        f=Path(stem+'.json')
        pair(json.loads(Path(source('ordinary')[0]+'.json').read_bytes()),json.loads(f.read_bytes()))
        audits.update(split54=[],split_training=digest(f))
    for j,seed in enumerate(SEEDS):
        folder,key=(root/'validation8741','valid-53000') if seed==8741 else (root/'search45'/'wave4'/str(seed),'start')
        v,item=extract(folder,seed,archive[j],sl[j],key,start,'base53')
        audits['base53'].append(item['record'])
        base.append(v)
        if with_split:
            folder,key=(root/'revisit53',stem) if seed==8741 else (root/'fiveBanks'/str(seed),'mean')
            v,item=extract(folder,seed,archive[j],sl[j],key,model,'split54')
            record={'record':item['record']}
            if seed==8741:
                assert item['record']==digest(root/'validation8741'/(stem+'-54000.json'))
            else:
                record.update(five_log('original','mean',seed,item,model,log,folder))
            audits['split54'].append(record)
            split.append(v)
    epochs['base53']=np.stack(base,axis=1)
    if with_split:
        epochs['split54']=np.stack(split,axis=1)
    assert all(v.shape==(2,*sl.shape) for v in epochs.values())
    return epochs,sl,audits


def timeline(panel,sl,reps=5000):
    """Compare each measured point to the common start and each preceding point."""
    assert set(panel)==set(SHAS)|{a+str(t) for a in ARMS for t in AGES}
    totals={}
    clean={}
    for name,(y,t) in panel.items():
        assert y.shape==sl.shape
        metrics=indicators(y,t)
        clean[name]=metrics['clean']
        totals[name]={k:v.sum((0,2)).tolist() for k,v in metrics.items()}
    paths={a:['base53',FIRST[a],*[a+str(i) for i in AGES]] for a in ARMS}
    pairs={}
    shifts={}
    shared=np.stack(list(clean.values())).all(0)
    assert shared.any()
    for a,order in paths.items():
        for j,b in enumerate(order[1:],1):
            for x in dict.fromkeys(['base53',order[j-1]]):
                name=b+'_minus_'+x
                pairs[name]={b:1,x:-1}
                shifts[name]=transition(panel[x][0],panel[b][0])
    out=estimate(clean,sl,pairs,reps=reps)
    for name,row in out.items():
        m=shifts[name]
        assert row['won']==m[1][0]+m[2][0] and row['lost']==sum(m[0][1:])
        row['transition']=m
    for a,order in paths.items():
        for j,b in enumerate(order[1:],1):
            c=out[b+'_minus_base53']
            delta=[out[order[i]+'_minus_'+order[i-1]] for i in range(1,j+1)]
            assert c['net']==sum(q['net'] for q in delta)
            for k in ('by_bank','by_task'):
                assert c[k]==np.sum([q[k] for q in delta],axis=0).tolist()
    common=dict(n=int(shared.sum()),mean_steps={name:float(v[1][shared].mean()) for name,v in panel.items()})
    return dict(order=paths,counts=totals,clean_changes=out,common=common)


def run(root):
    start,sl,files=starting(root)
    later,ids,provenance=read(root)
    assert np.array_equal(sl,ids)
    for k,stem in {**NAMES,'adaptive':'AdaptiveS68U5000'}.items():
        file=Path(stem+'.json')
        d=json.loads(file.read_bytes())
        assert digest(file)==provenance[k]
        assert d['parent' if k=='adaptive' else 'start']==SHAS[FIRST[k]]
    assert not set(start).intersection(later)
    result=timeline({**start,**later},sl)
    return dict(manifest=STAMP,tasks=list(TASKS),banks=list(SEEDS),trials=sl.size,
                checkpoint=SHAS,early=files,later=provenance,classes=['clean','safety','timeout'],**result)


if __name__=='__main__':
    assert len(sys.argv)==2
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
