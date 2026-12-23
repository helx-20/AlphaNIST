"""Equal-budget 65k and original 59k endpoints on the same pinned initial slots."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from catalog_suite import source as old
from development_pairs import estimate
from five_banks import BANKS
from five_development import audit,five_log,summary
from fixed_five import STAMP,TASKS,verify
from flat_transfer import lookup
from flat_source import START,TABLE,NAME
from global_suite import lanes
from grow_progress import same
from grow_state import AGES
from grow_suite import source as grown
from long_panel import indicators
from rank_sensitivity import draw
from replica_metric import check_slots
from state_risk import digest

BASE=('flatplain59','flowplain59','flowtree59')
END=('even','growplain','growtree')
METRICS=('clean','safety','timeout','by100')


def label(age):
    assert age in AGES
    return f'even{age//1000}'


def source(root,key):
    age,=[a for a in AGES if label(a)==key]
    path,v=lookup(root,NAME,age)
    assert path.name==f'model_{age}.pt' and v['parent']==START and v['table']==TABLE
    assert v['age']==age and v['ticks']==(age-58000)*32 and v['entropy_on']==min(age-58000,6000)
    assert v['entropy_off']==max(0,age-64000) and v['solver_faults']==0 and v['method']==NAME
    return path,dict(sha=v['model']['sha'],release=digest(path.parent/'record.json'),
                     **{k:v[k] for k in ('age','parent','method','log','initial','first','table','ratio',
                                       'training','pilot','lr','entropy_on','entropy_off')})


def job(root,host,key,seed):
    assert host=='original' and seed in BANKS
    folder=root/'fiveBanks'/str(seed)
    assert digest(folder/'bank.pt')==BANKS[seed]
    assert not any((folder/(key+t)).exists() for t in ('.json','-summary.json'))
    path,t=source(root,key)
    return folder,path,t['sha'],t['log'],BANKS[seed]


def formulas(new):
    u,p,t=new
    a,b,c=BASE
    return {
        'plain':{p:1,u:-1},'tree':{t:1,u:-1},
        'early_plain':{b:1,a:-1},'early_tree':{c:1,a:-1},
        'delta_uniform':{u:1,a:-1},'delta_plain':{p:1,b:-1},'delta_tree':{t:1,c:-1},
        'change_plain':{p:1,u:-1,b:-1,a:1},'change_tree':{t:1,u:-1,c:-1,a:1}}


def assess(values,slots,new,reps):
    rules=formulas(new)
    results=estimate(values,slots,rules,reps)
    for s in ('plain','tree'):
        def a(k):
            return results[k]['net']
        assert a('change_'+s)==a(s)-a('early_'+s)==a('delta_'+s)-a('delta_uniform')
        for group in ('by_task','by_bank'):
            np.testing.assert_array_equal(results['change_'+s][group],
                                          np.subtract(results[s][group],results['early_'+s][group]))
    return results


def joint(values,slots,new,results,reps):
    """Same resampled indices and cluster denominators as estimate, with a two-comparison band."""
    names=('plain','tree')
    u=values[new[0]].astype(np.int8)
    z=np.stack([values[k].astype(np.int8)-u for k in new[1:]],axis=-1)
    margin=z.mean((0,1,2))*100.
    draws=draw(z,slots,reps)
    radius=float(np.percentile(abs(draws-margin).max(1),95))
    bands={}
    for i,name in enumerate(names):
        x=results[name]['macro']
        np.testing.assert_allclose(x['pp'],margin[i],atol=1.e-10,rtol=0)
        np.testing.assert_allclose(x['interval'],np.percentile(draws[:,i],[2.5,97.5]),atol=1.e-10,rtol=0)
        bands[name]=[float(margin[i]-radius),float(margin[i]+radius)]
    return dict(family=list(names),radius=radius,intervals=bands)


def collect(root,age):
    suffix=str(age//1000)
    new=tuple(m+suffix for m in END)
    sources={m:old(root,m) for m in BASE}
    sources[new[0]]=source(root,new[0])
    for m in new[1:]:
        sources[m]=grown(root,m)
    training={k:v for k,(_,v) in sources.items()}
    first=[v[0] for v in training[new[0]]['first']]
    for m in new[1:]:
        assert [v[0] for v in training[m]['first']]==first
    order=list(sources)
    models={k:(k,v[0]) for k,v in sources.items()}
    raw_data={k:[] for k in sources}
    records=[]
    slots=[]
    for j,(seed,sha) in enumerate(BANKS.items()):
        folder=root/'fiveBanks'/str(seed)
        assert digest(folder/'bank.pt')==sha
        row,raw,ix=audit(folder,seed,models)
        logs={}
        for m in order:
            r=row['models'][m]
            assert r['sha']==training[m]['sha']
            logs[m]=five_log('original',m,seed,r,sources[m][0],training[m]['log'],folder)
            # Both uniform 8741 entries run on GPU1, as do the two split entries.
            assert logs[m]['gpu']==(int(m in (BASE[0],BASE[2],new[0],new[2])) if not j else (j-1)%2)
            raw_data[m].append(lanes(folder/(m+'.json'),r,raw[m]))
        records.append(dict(**row,logs=logs))
        slots.append(ix)
    out=dict(machine='original',at=age,order=order,tasks=list(TASKS),trials=102400,slots=37530,
             manifest=STAMP,records=records,training=training,totals=summary(records,order))
    verify(out)
    proof={}
    for file,group in (('catalog59.json',BASE),(f'grow{suffix}.json',new[1:])):
        ref=json.loads(Path(file).read_bytes())
        same(out,ref,group)
        proof[file]=digest(Path(file))
    parent=Path('catalog58.json')
    c=json.loads(parent.read_bytes())
    assert verify(c)==verify(out) and c['at']==58000
    for a,b in zip(BASE,new,strict=True):
        assert training[b]['parent']==c['totals'][a[:-2]+'58']['sha']
    proof[parent.name]=digest(parent)
    panel={k:indicators(*np.stack(rows,axis=1)) for k,rows in raw_data.items()}
    slots=np.stack(slots)
    check_slots(slots)
    return out,proof,panel,slots,new


def run(root,age,reps=5000):
    out,proof,panel,slots,new=collect(root,age)
    counts={m:{k:int(v.sum()) for k,v in rows.items()} for m,rows in panel.items()}
    for m,c in counts.items():
        assert c['clean']==out['totals'][m]['success'] and c['safety']+c['timeout']+c['clean']==102400
    effects={}
    for k in METRICS:
        v={m:d[k] for m,d in panel.items()}
        effects[k]=assess(v,slots,new,reps)
        for key,terms in formulas(new).items():
            assert effects[k][key]['net']==sum(counts[m][k]*coef for m,coef in terms.items())
    for key in formulas(new):
        assert sum(effects[k][key]['net'] for k in METRICS[:3])==0
    simultaneous=joint({m:d['clean'] for m,d in panel.items()},slots,new,effects['clean'],reps)
    return dict(**out,checks=proof,counts=counts,effects=effects,bootstrap=reps,
                endpoint=age==65000,simultaneous=simultaneous)


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    if len(sys.argv)==5:
        print(*job(root,sys.argv[2],sys.argv[3],int(sys.argv[4])))
    else:
        assert len(sys.argv)==3
        print(json.dumps(run(root,int(sys.argv[2])),indent=2,allow_nan=False))
