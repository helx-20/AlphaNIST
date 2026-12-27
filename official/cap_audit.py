"""Read all paired outcomes and audit a read-only first-threshold observer."""
from pathlib import Path
from hashlib import sha256
from ast import literal_eval
import json,sys
import numpy as np
from cap_source import confirm,ARMS,SEEDS,PANEL,HERE,digest,base
from cap_instrument import instrument,EVAL
from action_terminal import enabled,FLAGS,TAGS,GUARD
from five_development import five_log
from five_report import summarize

LOCK='170ac46bf221d74ad37cca38134f739d195a5d8e620975554fb68ac99aeaf6d2'
EXEC='7ff65b9d4ece2882ae79fddecc1b87ec89c7083c4a4b5514d3553ff1bbd6f498'
CHECK='60a849c35ccb6217739aca4082b8657e1153987c9c31cc3ccedbb187da992857'
OUT=('clean','safety','timeout')


def verified(root,key,seed,folder,model,sha,log,bank,new,entry):
    label=key if new else key[1:]
    path=folder/(label+'.json')
    row=dict(sha=sha,record=digest(path))
    h=five_log('original',label,seed,row,model,log,folder)
    assert h['gpu']==1
    if not new:
        assert h==entry['logs'][label] and row['record']==entry['models'][label]['record']
    lines=Path(f'five-{label}-{seed}.log').read_text().splitlines()
    enabled(lines,1)
    logged=[line for line in lines if line.startswith('CAP_ORIGINAL ')]
    p=sha256(instrument(HERE/'evaluate.py').encode()).hexdigest()
    assert logged==([f'CAP_ORIGINAL {EVAL} CAP_PROBE {p}'] if new else [])
    assert [int(s.split()[1]) for s in lines if s.startswith('EVAL_MARGIN ')]==list(range(seed,seed+8))
    done=[literal_eval(s.split(' ',2)[2]) for s in lines if s.startswith('EVAL_DONE ')]
    record=json.loads(path.read_bytes())
    assert record['bank']==bank and tuple(record['info']['tags'])==TAGS
    assert record['horizon_steps']==375 and record['quick_per_task']==4096
    assert len(record['trials'])==len(entry['initial'])==len(done)==8
    for i,t in enumerate(record['trials']):
        assert t['sha']==sha and t['model']==model.name and t['seed']==seed+i
        assert t['factor']==(0. if new else .9) and t['excluded']==0
        assert t['initial']==entry['initial'][i] and tuple(t['flags'])==FLAGS
        assert t['lane']==list(range(2560))
        assert t['task']==[t['names'].index(task) for task in record['info']['tasks'] for _ in range(512)]
        raw=np.array(t['outcome'])
        assert raw.shape==(2560,5) and done[i]==[0,*raw.sum(0).tolist()]
        assert ('first_cross_09' in t)==new
        n09,n10=t['raw_over_09_10']
        assert 0<=n10<=n09<=sum(t['length'])
        if new:
            first=np.asarray(t['first_cross_09'])
            assert first.shape==(2560,2) and np.issubdtype(first.dtype,np.integer)
            first=first[:,0]
            assert (first>0).sum()<=n09<=np.maximum(0,np.where(first>0,np.array(t['length'])-first+1,0)).sum()
    assert summarize(record)==json.loads((folder/(label+'-summary.json')).read_bytes())
    return record,dict(**row,**h)


def outcome(flags,length):
    assert flags.shape==(len(length),5) and np.isin(flags,[0,1]).all()
    assert (length>=1).all() and (length<=375).all()
    assert np.issubdtype(length.dtype,np.integer)
    assert flags.any(1).all() and np.array_equal(flags[:,4],length==375)
    hazard=flags[:,:3].any(1)
    return np.where(hazard,1,np.where(flags[:,3]>0,0,2))


def transitions(a,b,la,lb,hits):
    x=outcome(a,la)
    y=outcome(b,lb)
    assert x.shape==y.shape and hits.shape==(len(x),2)
    assert np.issubdtype(hits.dtype,np.integer)
    t,mask=hits.T
    assert ((t>=0)&(t<=lb)).all() and ((mask>=0)&(mask<=127)).all()
    assert np.array_equal(t==0,mask==0)
    joint=(mask[:,None]&(2**np.arange(7)))!=0
    cross=(x==2)&(y==1)
    lag=lb-t
    table=np.bincount(3*x+y,minlength=9).reshape(3,3)
    def profile(v):
        hit=v&(t!=0)
        when=[int((hit&(lag==0)).sum()),int((hit&(lag>0)).sum()),int((v&~hit).sum())]
        assert sum(when)==int(v.sum())
        return dict(n=int(v.sum()),same_later_none=when,joints=joint[v].sum(0).tolist(),
                    multi=int((joint[v].sum(1)>1).sum()),
                    hazards=b[v,:3].sum(0).tolist(),
                    multi_hazard=int((b[v,:3].sum(1)>1).sum()),
                    step_sum=int(t[hit].sum()),end_sum=int(lb[hit].sum()))
    assert int(table.sum())==len(x)
    return dict(n=len(x),table=table.tolist(),old=table.sum(1).tolist(),new=table.sum(0).tolist(),
                time_to_hazard=profile(cross),all_episodes=profile(np.ones(len(x),bool)),
                changed_no_cross=int(((x!=y)&(t==0)).sum()),unmatched_length_no_cross=int(((la!=lb)&(t==0)).sum()),
                steps=[int(la.sum()),int(lb.sum())])


def data(old,new):
    assert old['info']==new['info'] and old['info']['tasks'][-1]=='rj45'
    stack=[]
    keys=('seed','model','sha','initial','names','flags','lane','task','start_xy_z_tilt','tag','slots')
    for a,b in zip(old['trials'],new['trials'],strict=True):
        for item in keys:
            assert a[item]==b[item],item
        stack.append([a['outcome'],b['outcome'],a['length'],b['length'],b['first_cross_09']])
    return tuple(np.concatenate(part) for part in zip(*stack,strict=True))


def stats(array,nt):
    assert all(len(x)==20480*nt for x in array)
    markers=np.tile(np.repeat(np.arange(5),512),8*nt)
    tasks=[transitions(*(a[markers==j] for a in array)) for j in range(5)]
    full=transitions(*array)
    assert np.array_equal(np.sum([r['table'] for r in tasks],axis=0),full['table'])
    return dict(tasks=tasks,full=full)


def matched(rj,inputs,train):
    from action_terminal import count
    assert len(rj)%4096==0
    n=len(rj)//4096
    ix=np.tile(np.arange(2560)>=2048,n*8)
    train=np.asarray(train)
    assert train.shape==(7,5) and np.array_equal(train[:,0],train[:,1:4].sum(1))
    assert (train[:,0]>0).all()
    cells={}
    for suffix,k in [('old',0),('new',1)]:
        flags=inputs[k][ix].astype(bool)
        length=inputs[k+2][ix]
        for limit in (350,375):
            cells[suffix+str(limit)]=count(rj,flags,length,limit)
    sizes=cells['old375'][:,0]
    assert (sizes>0).all() and sum(sizes)==4096*n
    def mean(t):
        return (sizes/sizes.sum()@(t[:,1:4]/t[:,0,None])).tolist()
    for c in cells.values():
        assert np.array_equal(sizes,c[:,0])
        np.testing.assert_allclose(mean(c),c[:,1:4].sum(0)/sum(sizes))
    same={k:mean(t) for k,t in cells.items()}
    same['training']=mean(train)
    original=train[:,1:4].sum(0)/train[:,0].sum()
    # Each difference uses the same recorded reference. The last is a residual, not a cause.
    chain=[original,*map(np.asarray,[same[x] for x in ('training','new350','old350','old375')])]
    delta=np.diff(chain,axis=0)
    np.testing.assert_allclose(delta.sum(0),chain[-1]-chain[0],atol=1.e-14)
    for r in chain:
        assert np.isclose(r.sum(),1.)
    return dict(tables={k:v.tolist() for k,v in cells.items()},raw=original.tolist(),
                at_mix=same,train_to_standard=delta.tolist())


def one(root,m,seed,panel):
    label=base.key(72,m,73)
    key='u'+label
    entry,=[a for a in panel['records'] if a['seed']==seed]
    source=confirm(root,key,seed)
    (a,ha),(b,hb)=[verified(root,key,seed,*source,v,entry) for v in (False,True)]
    assert panel['tasks']==a['info']['tasks']
    inputs=data(a,b)
    row=stats(inputs,1)
    x=entry['models'][label]
    assert [item['old'] for item in row['tasks']]==[list(t) for t in zip(x['by_task'],x['safety'],x['timeout'],strict=True)]
    tags=np.array([v for trial in a['trials'] for v in trial['tag'][-512:]])
    return dict(seed=seed,bank=entry['bank'],sha=source[2],old=ha,new=hb,**row),inputs,tags


def run(root):
    files={name:digest(HERE/name) for name in ['FOCUS_CAP_CN.md','focusPoint73.json','cap_source.py','cap_instrument.py','evaluate.py','guard.py','cap_audit.py']}
    assert list(files.values())[:-1]==[LOCK,PANEL,CHECK,EXEC,EVAL,GUARD]
    panel=json.loads((HERE/'focusPoint73.json').read_bytes())
    fname='focusTerminal73.json'
    files[fname]=digest(HERE/fname)
    assert files[fname]=='003ace23116c63d8b68c6d41b94fb87d573cd46fa7b8509c098acf2b3d9cf3af'
    train=json.loads((HERE/fname).read_bytes())
    assert train['files']=={'focusPoint73.json':PANEL} and tuple(train['tags'])==TAGS
    assert train['columns']==['completed','clean','safety','timeout','steps']
    results={}
    for m in ARMS:
        records,arrays,tags=zip(*(one(root,m,s,panel) for s in SEEDS),strict=True)
        both=tuple(np.concatenate(col) for col in zip(*arrays,strict=True))
        combined=stats(both,2)
        for j,t in enumerate(combined['tasks']):
            assert np.array_equal(sum(np.array(r['tasks'][j]['table']) for r in records),t['table'])
        match=matched(np.concatenate(tags),both,train['results'][m]['training'])
        for t in ('old','new'):
            z=np.asarray(match['tables'][t+'375']).sum(0)[1:4]
            assert z.tolist()==combined['tasks'][-1][t]
        results[m]=dict(banks=records,matched=match,**combined)
    return dict(files=files,age=73000,task_names=panel['tasks'],axis=OUT,arms=results,
                hazards=FLAGS[:3],seeds=SEEDS,terms=['standard_09','train_setting'],gpu=1)


if __name__=='__main__':
    assert len(sys.argv)==2
    print(json.dumps(run(Path(sys.argv[1])),indent=1,allow_nan=False))
