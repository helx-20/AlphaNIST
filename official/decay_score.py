"""Estimate matched 900 minus 300 and both versus ordinary PPO on five opened banks."""
import json
from pathlib import Path
import sys
import numpy as np

from decay_data import STAMP,folder,manifest
from decay_design import ARMS,PAIRS,TABLES,check,grid
from five import TASKS
from search_scoring import audit,contrasts
from search_training import pair
from state_risk import digest,load
from start_groups import TAGS


def direction(net,interval):
    assert len(net)==3 and len(interval)==2 and interval[0]<=interval[1]
    if min(net)>0 and interval[0]>0:
        return 'long'
    if max(net)<0 and interval[1]<0:
        return 'history'
    return 'unresolved'


def compute(ys,slots,reps=5000):
    assert len(TABLES)==len(TASKS)==5 and slots.ndim==3 and slots.shape[:2]==(5,5)
    assert set(ys)==set(grid()) and all(v.shape==slots.shape and np.isin(v,[0,1]).all() for v in ys.values())
    y={a:np.stack([ys[a+str(s)] for s in PAIRS],-1).astype(np.int8) for a in ARMS}
    gaps={}
    table={}
    for p in manifest()['estimates']:
        left,right=p.split('-')
        z=y[left]-y[right]
        net=z.sum((0,1,2)).tolist()
        table[p]=dict(net=net,wins=(z==1).sum((0,1,2)).tolist(),losses=(z==-1).sum((0,1,2)).tolist(),
                      by_bank=z.sum((1,2)).tolist(),by_task=z.sum((0,2)).tolist())
        for i,s in enumerate(PAIRS):
            gaps[p+str(s)]=z[:,:,:,i]
        gaps[p]=z.mean(-1)
    np.testing.assert_allclose(gaps['long-history'],gaps['long-ordinary']-gaps['history-ordinary'],atol=1e-12)
    ci=contrasts(np.stack(list(gaps.values()),axis=-1),slots,list(gaps),reps)
    for p,d in table.items():
        for i,s in enumerate(PAIRS):
            assert d['wins'][i]-d['losses'][i]==d['net'][i]
            assert abs(d['net'][i]*100./slots.size-ci[p+str(s)]['macro']['pp'])<1.e-10
        assert abs(sum(d['net'])*100./(3*slots.size)-ci[p]['macro']['pp'])<1.e-10
    verdict=direction(table['long-history']['net'],ci['long-history']['macro']['interval'])
    result={}
    for k,x in y.items():
        result[k]=dict(per_pair_success=x.sum((0,1,2)).tolist(),trials=x.size,macro=float(x.mean()))
    return dict(summary=result,counts=table,intervals=ci,matched_direction=verdict)


def profile(ys,slots,cells,result,reps=5000):
    """Decompose the matched contrasts without changing any primary resampling."""
    assert slots.shape==cells.shape and cells.dtype.kind in 'iu'
    assert ((cells>=0)&(cells<35)).all()
    assert (cells%5==np.arange(5)[None,:,None]).all()
    for labels,table in zip(cells,slots,strict=True):
        _,idx,inv=np.unique(table.ravel(),return_index=True,return_inverse=True)
        assert np.array_equal(labels.ravel()[idx][inv],labels.ravel())
    assert len(TAGS)==7 and TAGS[6]=='start_near_grasped' and TASKS[0]=='gear_mesh_large'
    data={}
    matrix={}
    for p in manifest()['estimates']:
        left,right=p.split('-')
        z=np.stack([ys[left+str(s)].astype(np.int8)-ys[right+str(s)].astype(np.int8)
                    for s in PAIRS],axis=-1)
        parts=[]
        for i in range(35):
            keep=cells==i
            sub=z[keep]
            parts.append(dict(cell=i,task=TASKS[i%5],tag=TAGS[i//5],per_pair=int(keep.sum()),
                              net=sub.sum(0).tolist(),won=(sub==1).sum(0).tolist(),
                              lost=(sub==-1).sum(0).tolist()))
        assert sum(r['per_pair'] for r in parts)==slots.size
        for k,field in [('net','net'),('won','wins'),('lost','losses')]:
            np.testing.assert_array_equal(np.sum([r[k] for r in parts],0),result['counts'][p][field])
        matrix[p]=z.mean(-1)
        matrix[p+'.focus']=matrix[p]*(cells==30)
        matrix[p+'.rest']=matrix[p]*(cells!=30)
        data[p]=dict(cells=parts)
    ci=contrasts(np.stack(list(matrix.values()),axis=-1),slots,list(matrix),reps)
    for p,row in data.items():
        for k in ('pp','interval'):
            np.testing.assert_allclose(ci[p]['macro'][k],result['intervals'][p]['macro'][k],
                                       atol=1e-10,rtol=0)
        row.update(focus=ci[p+'.focus']['macro'],rest=ci[p+'.rest']['macro'])
        assert abs(row['focus']['pp']-sum(row['cells'][30]['net'])*100./(3*slots.size))<1e-10
        assert abs(row['focus']['pp']+row['rest']['pp']-ci[p]['macro']['pp'])<1e-10
    return data


def run(root):
    design=manifest()
    trials=grid()
    models={}
    training={}
    for k,t in trials.items():
        report,path=check(root,k)
        models[k]=(k,path)
        training[k]=dict(model=digest(path),log=report['log'],report=digest(Path(t.stem+'.json')),
                         counts=report['total'],ranks=[{v:r[v] for v in ('seed','bank','initial','material','record')}
                                                       for r in report['ranks']])
        if t.name!='ordinary':
            pair(json.loads(Path(t.control.stem+'.json').read_text()),report)
    all_banks=[]
    for seed,expected in zip(TABLES,design['banks'],strict=True):
        f=folder(root,seed)
        q,x,s=audit(f,seed,models)
        assert s.shape==(5,4096)
        for k in ('bank','seed','slots','initial'):
            assert q[k]==expected[k],(seed,k)
        for k,v in q['models'].items():
            if seed==8741 and k in design['reuse']:
                assert v['record']==design['reuse'][k]['record']
            else:
                verify_evaluation(k,seed,v,training[k],expected,f)
        all_banks.append((q,x,s))
    records,results,slots=zip(*all_banks,strict=True)
    z={k:np.stack([row[k] for row in results],0) for k in models}
    slots=np.stack(slots)
    result=compute(z,slots)
    cells=np.stack([load(folder(root,seed)/'bank.pt')['cells'].long().numpy()[slot]
                    for seed,slot in zip(TABLES,slots,strict=True)])
    return dict(plan=STAMP,training=training,tasks=list(TASKS),evaluations=list(records),
                **result,secondary=profile(z,slots,cells,result))


def verify_evaluation(key,seed,score,record,expected,path):
    log=Path(f'decay-{seed}-{key}.log')
    lines=log.read_text().splitlines()
    assert not any(('Traceback' in x or 'Error:' in x or 'SOLVER_FAULT' in x) for x in lines)
    assert sum(x.startswith('EVAL_DONE 2560 ') for x in lines)==8
    rec,=[x.split() for x in lines if x.startswith('DECAY_EVAL ')]
    assert rec[1:3]==[key,str(seed)] and rec[3] in list('0123')
    assert rec[4:]==[record['model'],record['log'],expected['bank'],STAMP,digest(Path(__file__).with_name('evaluate.py'))]
    assert score['sha']==record['model']
    summary=digest(path/(key+'-summary.json'))
    assert lines[-1]==f"DECAY_VERIFIED {key} {seed} {score['record']} {summary}"


if __name__=='__main__':
    assert len(sys.argv)==2
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
