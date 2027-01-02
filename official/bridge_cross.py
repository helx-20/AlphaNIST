"""Paired five-bank, common-card comparisons for the full fixed schedule."""
import json,sys
from pathlib import Path

import numpy as np
from bridge_stats import groups,draw_by_task,intervals,diff
from bridge_rules import TEST,ORIGINAL,RISK,source,STAGE,digest
from bridge_read import load_verified
from bridge_gate import paired
from bridge_note import CARDS,ARMS,check


AGES=(114,115,117,119,120)
CODES=('new','high')
SEED=143302


def cohort(root,folder):
    old=[load_verified(root,'base','old',seed,card) for seed,card in zip(TEST,CARDS[2:],strict=True)]
    slots=groups(np.stack([z[1]['slots'] for z in old]))
    base=groups(np.stack([z[1]['y'] for z in old]))
    assert sum(len(np.unique(x)) for x in slots)==37530
    stamps={}
    results={}
    for a in AGES:
        for v in ARMS:
            name=v+str(a)
            f=folder/('bridge'+name+'.json')
            doc=json.loads(f.read_bytes())
            check(doc,v,a)
            assert doc['old']==ORIGINAL and doc['model']==source(root,name)['sha']
            assert doc['risk']==RISK and doc['grid']==digest(root/STAGE/'grid.json')
            assert doc['lock']==digest(root/STAGE/('lock-'+name+'.json'))
            stamps[f.name]=digest(f)
            assert [z[0] for z in old]==doc['records']['test']['old']
            for c in CODES:
                x=[]
                for before,seed,card,row in zip(old,TEST,CARDS[2:],doc['records']['test'][c],strict=True):
                    after=load_verified(root,name,c,seed,card)
                    paired(before,after)
                    assert after[0]==row
                    x.append(after[1]['y'])
                y=groups(np.stack(x))
                assert diff(base,y)==doc['test']['paired'][c+'_old']
                results[a,v,c]=y
            assert diff(results[a,v,'new'],results[a,v,'high'])==doc['test']['paired']['high_new']
    return stamps,slots,base,results


def analyze(slots,base,results,reps=5000):
    assert set(results)=={(a,v,c) for a in AGES for v in ARMS for c in CODES}
    assert base.shape==slots.shape==(5,5,4096)
    metrics={}
    vectors={}
    def add(k,new,ref):
        assert k not in metrics and new.shape==ref.shape==slots.shape
        assert all(a.dtype.kind in 'iu' and np.isin(a,(0,1,2)).all() for a in (new,ref))
        metrics[k]=diff(ref,new)
        delta=(new==0).astype('i1')-(ref==0).astype('i1')
        assert delta.sum()==metrics[k]['net']
        metrics[k]['by_bank']=delta.sum((1,2)).tolist()
        vectors[k]=delta
    for a in AGES:
        for v in ARMS:
            k=f'{a}_{v}_'
            for c in CODES:add(k+c+'_old',results[a,v,c],base)
            add(k+'high_new',results[a,v,'high'],results[a,v,'new'])
            assert np.array_equal(vectors[k+'high_old']-vectors[k+'new_old'],vectors[k+'high_new'])
        for high,low in (('fcha','fnhb'),('ffhb','fcha')):
            for c in CODES:
                k=f'{a}_{high}_{low}_{c}'
                add(k,results[a,high,c],results[a,low,c])
                assert np.array_equal(vectors[k],vectors[f'{a}_{high}_{c}_old']-vectors[f'{a}_{low}_{c}_old'])
    for v in ARMS:
        for c in CODES:
            add(f'change_{v}_{c}',results[120,v,c],results[115,v,c])
    assert len(metrics)==71
    samples=draw_by_task(np.stack(list(vectors.values()),-1),slots,reps,SEED).mean(0)
    points={k:v['net']/1024 for k,v in metrics.items()}
    stats=intervals(points,dict(zip(points,samples.T,strict=True)),tuple(points))
    return dict(stats=stats,paired=metrics,old_fail=int((base!=0).sum()),ages=list(AGES),
                trials=base.size,draws=reps,seed=SEED)


if __name__=='__main__':
    files,s,b,r=cohort(Path(sys.argv[1]),Path(sys.argv[2]))
    print(json.dumps(dict(files=files,**analyze(s,b,r)),sort_keys=True,allow_nan=False))
