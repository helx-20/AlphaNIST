"""Action scale sensitivity on the five planned endpoints, all paired by test slot."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from along_panel import source,report,check
from common_outcomes import TYPES
from dose_source import value,metadata,make,endpoint,STAGES,CELLS,MULT,CARDS,HERE,SEEDS
from five_banks import BANKS
from five_development import audit,five_log,summary
from fixed_five import TASKS,STAMP,verify
from global_suite import lanes
from grow_progress import same
from long_panel import indicators
from rank_sensitivity import draw_by_task
from replica_metric import check_slots
from state_risk import digest

PROGRAM='ea2b41eb2155b688788c92d13f094762043a5c4698ed31a5b852c132bf3abd0a'
BASE='6e436a4df7cf97ba31fdc249a8880a90a13462a5db465b2cd74594954ae73d7b'
PAIRS={'split76':{'z76p76':1,'z76r76':-1},'split80':{'z76p80':1,'z76r80':-1},
       'change':{'z76p80':1,'z76r80':-1,'z76p76':-1,'z76r76':1},
       'quad_updates':{'z76q76':1,'z76r76':-1},'quad_steps':{'z76q76':1,'z76r80':-1}}


def design():
    out={}
    for name,small in PAIRS.items():
        native={CELLS[k]:v for k,v in small.items()}
        change={**small,**{k:-v for k,v in native.items()}}
        assert len(change)==2*len(small) and sum(small.values())==0
        out.update({name+'_small':small,name+'_native':native,name+'_delta':change})
    assert len(out)==15
    return out


def compare(data,slots,reps=5000):
    cols=list(data)
    rules=design()
    assert set(cols)==set(CELLS)|set(CELLS.values()) and len(cols)==10
    w=np.array([[r.get(x,0) for r in rules.values()] for x in cols],dtype=np.int16)
    assert w.shape==(10,15) and not w.sum(0).any()
    def matrix(field):
        y=np.stack([data[k][field] for k in cols],axis=-1)
        assert y.shape==(*slots.shape,10) and y.dtype==np.bool_
        return y
    arr=np.concatenate([matrix(k) for k in TYPES[:3]],axis=-1)
    assert np.all(arr.reshape(*slots.shape,3,10).sum(-2)==1)
    draws=draw_by_task(arr,slots,reps).mean(0).reshape(reps,3,10)@w
    assert np.max(np.abs(draws.sum(1)))<1.e-10
    rows={k:dict(coefficients=r) for k,r in rules.items()}
    critical={}
    for j,k in enumerate(TYPES[:3]):
        delta=arr[...,j*10:(j+1)*10].astype(np.int16)@w
        val=delta.mean((0,1,2))*100
        boot=draws[:,j,:]
        se=boot.std(0,ddof=1)
        assert (se>1.e-12).all()
        q=float(np.quantile(np.max(np.abs(boot-val)/se,axis=1),.95))
        critical[k]=q
        for i,key in enumerate(rows):
            z=delta[...,i]
            d=float(val[i])
            h=float(se[i])*q
            rows[key][k]=dict(net=int(z.sum()),pp=d,by_task=z.sum((0,2)).tolist(),by_bank=z.sum((1,2)).tolist(),
                              joint=[d-h,d+h],se=float(se[i]),single=np.quantile(boot[:,i],[.025,.975]).tolist())
    for k in PAIRS:
        for field in TYPES[:3]:
            a,b,c=[rows[k+'_'+x][field] for x in ('small','native','delta')]
            for name in ('net','by_task','by_bank'):
                assert np.array_equal(np.asarray(a[name])-b[name],c[name])
    return dict(contrasts=rows,critical=critical,family=len(rows),draws=reps,seed=7341)


def collect(root,stages):
    assert digest(HERE/'dose_source.py')==PROGRAM and digest(metadata('base'))==BASE
    keys=[k for stage in stages for k in STAGES[stage]]
    names=[CELLS[k] for k in keys]
    parents={k:value(root,k) for k in keys}
    training={CELLS[k]:v[1] for k,v in parents.items()}
    actors={}
    docs={}
    hashes={}
    proofs={}
    previous={}
    for stage in stages:
        f=metadata(stage)
        jobs=json.loads(f.read_bytes())
        assert jobs==make(root,stage,False,parents)
        docs[f.name]=digest(f)
        for key in STAGES[stage]:
            name=CELLS[key]
            p,d=parents[key]
            for col,path,h,src in [(key,endpoint(root,key),jobs['models'][key]['sha'],docs[f.name]),
                                   (name,p,d['sha'],d['log'])]:
                actors[col]=(col,path)
                hashes[col]=h
                proofs[col]=src
            prior=report(name)
            previous[name]=json.loads(prior.read_bytes())
            assert previous[name]['training'][name]==d
            docs[prior.name]=digest(prior)
    assert len(set(hashes.values()))==len(actors)==2*len(keys)
    p,r=CELLS['z76p76'],CELLS['z76r76']
    if 'last' in stages:
        c,d=CELLS['z76p80'],CELLS['z76r80']
        pairs=[(p,r),(c,d)]
        check({k:training[k] for row in pairs for k in row},'price',pairs)
    if 'quad' in stages:
        q=training[CELLS['z76q76']]
        assert q['parent']==training[p]['parent']==training[r]['parent']
        assert q['first'][:2]==training[p]['first']==training[r]['first']
        assert q['initial'][:2]==training[p]['initial']==training[r]['initial']
        assert q['quad']['steps']==2097152000
    slots=[]
    records=[]
    results={k:[] for k in actors}
    for j,(s,h) in enumerate(BANKS.items()):
        folder=root/'fiveBanks'/str(s)
        assert digest(folder/'bank.pt')==h and s==SEEDS[j]
        rec,raw,slot=audit(folder,s,actors)
        logs={}
        for n,(_,path) in actors.items():
            row=rec['models'][n]
            assert hashes[n]==row['sha']
            logs[n]=five_log('original',n,s,row,path,proofs[n],folder)
            assert logs[n]['gpu']==CARDS[j]
            if n in keys:
                lines=Path(f'five-{n}-{s}.log').read_text().splitlines()
                st,=[u for u,z in STAGES.items() if n in z]
                assert [l for l in lines if l.startswith(('DOSE_76 ','MEAN_ACTIONS '))]==[
                    f'DOSE_76 {n} evaluate.py {PROGRAM} {st} {MULT}']
            results[n].append(lanes(folder/(n+'.json'),row,raw[n]))
        records.append(dict(**rec,logs=logs))
        slots.append(slot)
    slots=np.stack(slots)
    check_slots(slots)
    d=dict(machine='original',inputs=docs,stages=list(stages),order=list(actors),records=records,
           manifest=STAMP,trials=102400,slots=37530,tasks=list(TASKS),training=training,
           totals=summary(records,list(actors)),devices=CARDS,program=PROGRAM,multiplier=MULT)
    mark=verify(d)
    for n in names:
        assert verify(previous[n])==mark
        same(d,previous[n],[n])
    data={n:indicators(*np.stack(v,axis=1)) for n,v in results.items()}
    for n,row in d['totals'].items():
        for key,field in [('clean','by_task'),('safety','safety'),('timeout','timeout')]:
            assert row[field]==data[n][key].sum((0,2)).tolist()
    return d,data,slots


def run(root,phase):
    assert phase in ('base','quad','all')
    steps=list(STAGES)[:{'base':1,'quad':2,'all':3}[phase]]
    d,data,slots=collect(root,steps)
    if phase=='all':
        d.update(compare(data,slots))
    return d


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2]),indent=2,allow_nan=False))
