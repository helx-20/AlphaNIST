"""One frozen-policy contrast from NOISE_PLAN_CN. Uses no training or new test slots."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from development_pairs import estimate
from five_banks import BANKS
from five_development import audit,five_log,summary
from fixed_five import STAMP,TASKS,SEEDS,verify
from global_suite import lanes
from long_panel import indicators
from noise_cross import prepare,sources,checkpoint,CROSS
from noise_effect import specification
from replica_metric import check_slots
from state_risk import digest,load

OLD,MIX,NEW='w58','sdw58s59','w59'
ORDER=(OLD,MIX,NEW)
PARTS=('native','scale_first','actor_second')
FIELDS=('clean','safety','timeout','by100')
PROOF='5b056f759ff727bdb3bba90d91ee841bb00859f3679e160572195c01b87e25a6'


def verified_models(root):
    f=Path('noiseModels63.json')
    assert digest(f)==PROOF and CROSS[MIX]==(OLD,NEW)
    plan=json.loads(f.read_bytes())
    assert plan==prepare(root) and plan['selected']=='flowplain'
    files,meta=sources(root)
    fixed=plan['probe']
    base,mix,new=[fixed['cells'][n] for n in ORDER]
    assert fixed['n']==9600 and base['mean']==mix['mean']!=new['mean']
    assert base['std']!=mix['std']==new['std'] and len(new['std'])==8
    weights={k:load(files[k])['actor_state_dict'] for k in (OLD,NEW)}
    path,h,_=checkpoint(root,MIX,weights,meta)
    assert h==plan['models'][MIX]['sha']
    models={OLD:('flowplain58',files[OLD]),MIX:(MIX,path),NEW:('flowplain59',files[NEW])}
    originals={}
    for k in (OLD,NEW):
        stem,_=models[k]
        source=Path('catalog'+k[-2:]+'.json')
        assert digest(source)==plan['source'][k[-2:]]
        d=json.loads(source.read_bytes())
        verify(d)
        assert d['at']==int(k[-2:])*1000 and d['totals'][stem]['sha']==plan['sha'][k]
        originals[k]=d
    assert verify(originals[OLD])==verify(originals[NEW])
    return models,originals,plan


def one(root,seed,models,originals,plan):
    j=SEEDS.index(seed)
    folder=root/'fiveBanks'/str(seed)
    assert digest(folder/'bank.pt')==BANKS[seed]
    entry,clean,ids=audit(folder,seed,models)
    manifest=verify(originals[OLD])[j]
    assert {k:entry[k] for k in manifest}==manifest
    logs={}
    data={}
    for k,(stem,path) in models.items():
        row=entry['models'][k]
        train=PROOF if k==MIX else originals[k]['training'][stem]['log']
        logs[k]=five_log('original',stem,seed,row,path,train,folder)
        if k==MIX:
            assert row['sha']==plan['models'][k]['sha']
            assert logs[k]['gpu']==plan['models'][k]['gpu'][j]
        else:
            orig=originals[k]['records'][j]
            assert logs[k]==orig['logs'][stem] and row==orig['models'][stem]
        data[k]=lanes(folder/(stem+'.json'),row,clean[k])
    assert len({logs[k]['gpu'] for k in ORDER})==1
    return dict(**entry,logs=logs),data,ids


def measure(data,slots,reps=5000):
    assert tuple(data)==ORDER
    columns={}
    counts={}
    for k,(state,length) in data.items():
        assert state.shape==length.shape==slots.shape
        m=indicators(state,length)
        columns.update({k+'_'+f:m[f] for f in FIELDS})
        counts[k]={f:int(m[f].sum()) for f in FIELDS}
    spec=specification()['selected']
    assert spec['scale_first']=={OLD:-1,MIX:1} and spec['actor_second']=={MIX:-1,NEW:1}
    rules={f'{d}_{f}':{k+'_'+f:w for k,w in spec[d].items()} for d in PARTS for f in FIELDS}
    result=estimate(columns,slots,rules,reps=reps)
    parts={d:{f:result[d+'_'+f] for f in FIELDS} for d in PARTS}
    for d in PARTS:
        assert sum(parts[d][f]['net'] for f in ('clean','safety','timeout'))==0
        for f,r in parts[d].items():
            assert r['net']==sum(z*counts[m][f] for m,z in spec[d].items())
            assert r['net']==r['won']-r['lost']==sum(r['by_bank'])==sum(r['by_task'])
    for f in FIELDS:
        a,b,c=[parts[d][f] for d in PARTS]
        for k in ('by_task','by_bank','net'):
            assert np.array_equal(a[k],np.add(b[k],c[k]))
    return counts,parts


def run(root):
    models,old,plan=verified_models(root)
    records,panels,slots=zip(*(one(root,s,models,old,plan) for s in SEEDS))
    slots=np.stack(slots)
    check_slots(slots)
    out=dict(manifest=STAMP,tasks=list(TASKS),order=list(ORDER),records=list(records),
             trials=slots.size,slots=37530,totals=summary(records,list(ORDER)),
             source=PROOF,catalog=plan['source'],selected=plan['selected'],bootstrap=5000)
    assert verify(out)==verify(old[OLD])
    data={k:np.stack([r[k] for r in panels],axis=1) for k in ORDER}
    counts,parts=measure(data,slots)
    for k in ORDER:
        r=out['totals'][k]
        assert r['success']==counts[k]['clean']
        assert sum(r['safety'])==counts[k]['safety'] and sum(r['timeout'])==counts[k]['timeout']
        if k!=MIX:
            assert r==old[k]['totals'][models[k][0]]
    assert [counts[k]['clean'] for k in (OLD,NEW)]==[100921,101579]
    return dict(**out,counts=counts,parts=parts)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
