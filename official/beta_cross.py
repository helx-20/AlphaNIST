"""Paired five-bank, common-card comparisons for the entropy comparison."""
import json,sys
from pathlib import Path

import numpy as np
from bridge_stats import groups,draw_by_task,intervals,diff
from bridge_rules import TEST,ORIGINAL,RISK,source,STAGE,digest
from bridge_read import load_verified
from bridge_gate import paired
from bridge_note import CARDS,check


AGES=(114,115,117,119,120)
CODES=('new','high')
SEED=144313
OPEN=('fnhb','fcha','ffhb')
LOW=('fnhd','fcjd','ffjd')
ZERO=('fnhz','fcjz','ffjz')


def arms(a):
    assert a in AGES
    return OPEN+LOW+(ZERO if a==114 else ())


def cohort(root,folder,ages):
    old=[load_verified(root,'base','old',seed,card) for seed,card in zip(TEST,CARDS[2:],strict=True)]
    slots=groups(np.stack([z[1]['slots'] for z in old]))
    base=groups(np.stack([z[1]['y'] for z in old]))
    assert sum(len(np.unique(x)) for x in slots)==37530
    stamps={}
    results={}
    for a in ages:
        for v in arms(a):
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


def analyze(slots,base,results,ages=AGES,reps=5000):
    assert ages in (AGES,(114,))
    assert set(results)=={(a,v,c) for a in ages for v in arms(a) for c in CODES}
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
    primary=[]
    for a in ages:
        for i,ov in enumerate(OPEN):
            for c in CODES:
                pairs=[(LOW[i],ov)]
                if a==114:
                    pairs.extend([(ZERO[i],ov),(LOW[i],ZERO[i])])
                for v,w in pairs:
                    k=f'{a}_{v}_{w}_{c}'
                    add(k,results[a,v,c],results[a,w,c])
                    primary.append(k)
                if a==114:
                    k,l,t=primary[-3:]
                    assert np.array_equal(vectors[k],vectors[l]+vectors[t])
        for vs in ([LOW,ZERO] if a==114 else [LOW]):
            for v in vs:
                k=f'{a}_{v}_'
                for c in CODES:
                    add(k+c+'_old',results[a,v,c],base)
                add(k+'high_new',results[a,v,'high'],results[a,v,'new'])
                assert np.array_equal(vectors[k+'high_old']-vectors[k+'new_old'],vectors[k+'high_new'])
            for hi,lo in zip(vs[1:],vs):
                for c in CODES:
                    k=f'{a}_{hi}_{lo}_{c}'
                    add(k,results[a,hi,c],results[a,lo,c])
                    assert np.array_equal(vectors[k],vectors[f'{a}_{hi}_{c}_old']-vectors[f'{a}_{lo}_{c}_old'])
    if 120 in ages:
        for v in LOW:
            for c in CODES:
                add(f'change_{v}_{c}',results[120,v,c],results[115,v,c])
    other=[k for k in metrics if k not in primary]
    assert (len(primary),len(other))==((42,84) if ages==AGES else (18,26))
    def cluster(names):
        draws=draw_by_task(np.stack([vectors[k] for k in names],-1),slots,reps,SEED).mean(0)
        points={k:metrics[k]['net']/1024 for k in names}
        return intervals(points,dict(zip(names,draws.T,strict=True)),tuple(names))
    return dict(primary=cluster(primary),secondary=cluster(other),paired=metrics,old_fail=int((base!=0).sum()),
                ages=list(ages),trials=base.size,draws=reps,seed=SEED)


if __name__=='__main__':
    assert sys.argv[3] in ('114','all') and len(sys.argv)==4
    ages=(114,) if sys.argv[3]=='114' else AGES
    files,s,b,r=cohort(Path(sys.argv[1]),Path(sys.argv[2]),ages)
    print(json.dumps(dict(files=files,**analyze(s,b,r,ages)),sort_keys=True,allow_nan=False))
