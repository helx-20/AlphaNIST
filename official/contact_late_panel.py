"""Audit 89–92k contact sampling, reusing exactly the same unweighted controls."""
from pathlib import Path
import json,sys
import torch
import numpy as np
import seven_source as normal
import contact_late_source as extra
import contact_late_scale as smaller
import pick_end_scale as earlier
from reason_manifest import seal,verify_reasons
from replica_metric import check_slots
from flex_panel import f,BANKS,TWO

METHOD={'DR':'backdeep','A':'stepwise','XR':'boostback','XA':'boostflex'}
ARMS=tuple(METHOD)
SCALE={'DR':'D92','A':'A92','XR':'X92','XA':'Z92'}
AGES=(89,90,91,92)
assert tuple(f.BANKS)==BANKS and tuple(smaller.BANKS)==BANKS and tuple(earlier.BANKS)==BANKS


def check(m,v,x,age):
    lib=extra if m.startswith('X') else normal
    tag=METHOD[m]
    assert type(age) is int and age in AGES
    assert v['age']==age*1000 and v['parent']==x['sha'] and x['age']==88000
    assert v['recovery'] is True and v['clock']==v['dataset']==x['dataset']==tag
    assert v['copies']==x['copies']==lib.law(tag)['copies']
    assert v['initial_lr']==x['lr'] and v['initial_risk']==x['changes'][-1]['sha']
    assert x['changes'][-1]['at']==128000 and (v['entropy_on'],v['entropy_off'])==((age-88)*1000,0)
    assert [u['at'] for u in v['changes']]==[t for t in (64000,128000) if t<=(age-88)*32000]


def source(root,m,a,files,native=None):
    lib=extra if m.startswith('X') else normal
    name=lib.key(88,METHOD[m],a)
    path,proof=lib.source(root,name)
    assert [lib.device(name,s) for s in BANKS]==[0,0,1,0,1]
    if native is None:
        return name,path,proof['log'],proof
    assert a==92 and proof==native['training'][m]
    spec=earlier if m=='A' else smaller
    key=spec.key(SCALE[m])
    path=spec.metadata(key)
    doc=json.loads(path.read_bytes())
    files[path.name]=f.digest(path)
    assert f.digest(f.HERE/path.name)==files[path.name]
    assert json.loads(json.dumps(spec.make(root,SCALE[m],False),allow_nan=False))==doc
    assert proof==doc['train'] and doc['n']==9600
    x=doc['models'][key]
    assert list(doc['models'])==[key] and x['source']==proof['sha'] and x['name']==name
    assert x['multiplier']==.6 and x['gpu']==[0,0,1,0,1] and x['sha']==f.digest(spec.endpoint(root,key))
    return key,spec.endpoint(root,key),files[path.name],dict(proof,source_sha=proof['sha'],sha=x['sha'])


def tables(cells):
    assert len(cells)==4 and cells.dtype.kind in 'ui' and cells.min()>=0 and cells.max()<6
    counts={m:f.counts(u).tolist() for m,u in zip(ARMS,cells,strict=True)}
    by={m:np.stack([(u==i).sum((1,2)) for i in range(6)],axis=1).tolist()
        for m,u in zip(ARMS,cells,strict=True)}
    transitions={}
    for i,j in ((3,1),(2,0),(3,2),(1,0)):
        v=np.stack([np.bincount((a.astype(np.int64)*6+b).ravel(),minlength=36).reshape(6,6)
                    for a,b in zip(cells[j].swapaxes(0,1),cells[i].swapaxes(0,1),strict=True)])
        np.testing.assert_array_equal(v.sum(2).T,counts[ARMS[j]])
        np.testing.assert_array_equal(v.sum(1).T,counts[ARMS[i]])
        transitions[ARMS[j]+'_to_'+ARMS[i]]=v.tolist()
    return dict(counts=counts,by_bank=by,transfers=transitions)


def collect(root,age,six=False):
    assert type(age) is int and age in AGES and (not six or age==92)
    refs={}
    def prior(name):
        d=f.report(name)
        refs[name]=f.digest(Path(name))
        return d
    start=verify_reasons(prior('flexPoint88.json'))
    standard=prior(f'sevenPoint{age}.json')
    native=verify_reasons(prior('latePoint92.json')) if six else None
    data={m:source(root,m,age,refs,native) for m in ARMS}
    names=[v[0] for v in data.values()]
    ev={m:v[-1] for m,v in data.items()}
    assert len(set(names))==4 and len({v['sha'] for v in ev.values()})==4
    assert len({v['pilot'] for v in ev.values()})==4
    for m,v in ev.items():
        check(m,v,start['training'][m],age)
        if not six and m in ('DR','A'):
            assert v==standard['training'][data[m][0]]
    records=[]
    slots=[]
    rows=[]
    for i,s in enumerate(BANKS):
        folder=root/'fiveBanks'/str(s)
        assert f.digest(folder/'bank.pt')==f.BANKS[s]
        rec,raw,ix=f.audit(folder,s,{n:(n,p) for n,p,_,_ in data.values()})
        for ref in [start,standard]+([native] if six else []):
            assert all(rec[k]==ref['records'][i][k] for k in ('bank','seed','initial','slots'))
        logs={}
        batch=[]
        for m,(n,p,tag,v) in data.items():
            row=rec['models'][n]
            assert row['sha']==v['sha']
            logs[n]=f.five_log('original',n,s,row,p,tag,folder)
            assert logs[n]['gpu']==int(s in TWO)
            if not six and m in ('DR','A'):
                old=standard['records'][i]
                assert row==old['models'][n] and logs[n]==old['logs'][n]
            path=folder/(n+'.json')
            y,_=f.detail(path,row,f.lanes(path,row,raw[n]))
            batch.append(y)
        records.append(dict(**rec,logs=logs))
        slots.append(ix)
        rows.append(np.stack(batch))
    x=np.stack(rows,axis=1)
    assert x.shape==(4,5,5,4096)
    index=np.stack(slots)
    check_slots(index)
    doc=dict(at=age*1000,banks=BANKS,slots=37530,trials=index.size,scale=.6 if six else 1.,
             manifest=f.STAMP,reference=refs,records=records,tasks=f.TASKS,training=ev,**tables(x))
    return seal(doc,ARMS,names),x,index


if __name__=='__main__':
    torch.set_num_threads(2)
    key=sys.argv[2]
    print(json.dumps(collect(Path(sys.argv[1]),92 if key=='six' else int(key),key=='six')[0],
                     indent=2,allow_nan=False))
