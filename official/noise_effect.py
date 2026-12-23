"""Pair all crossed and native policies on the same five evaluation banks."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from development_pairs import estimate
from five_banks import BANKS
from five_development import audit,five_log,summary
from fixed_five import STAMP,SEEDS,TASKS,verify
from global_average import BASE,FIELDS,load_panel
from global_suite import lanes
from long_panel import indicators
from noise_cross import CONTROL,NATIVE,CROSS,checkpoint,prepare,sources
from replica_metric import check_slots
from state_risk import digest,load

# A is the reference. Change scale only (B), mean and normalization only (C), or both (D).
SQUARES={'selected':('w58','sdw58s59','sdw59s58','w59'),
         'uniform':('u58','sdu58s59','sdu59s58','u59'),
         'between':('u59','sdu59sw','sdw59su','w59')}


def specification():
    groups={}
    for g,(a,b,c,d) in SQUARES.items():
        assert CROSS[b]==(a,d) and CROSS[c]==(d,a)
        groups[g]=dict(native={d:1,a:-1},
                       scale_first={b:1,a:-1},actor_second={d:1,b:-1},
                       actor_first={c:1,a:-1},scale_second={d:1,c:-1},
                       interaction={d:1,c:-1,b:-1,a:1})
    groups['official']=dict(native={'w59':1,'old':-1},scale_first={'sdoldsw':1,'old':-1},
                            actor_second={'w59':1,'sdoldsw':-1})
    return groups


def measure(panel,slots,reps=5000):
    assert set(panel)==set(NATIVE)|set(CROSS)
    spec=specification()
    counts={}
    values={}
    for m,(label,length) in panel.items():
        assert label.shape==length.shape==slots.shape
        assert np.isin(label,[0,1,2]).all() and np.all((length>0)&(length<=375))
        v=indicators(label,length)
        counts[m]={f:int(v[f].sum()) for f in FIELDS}
        values.update({m+'_'+f:v[f] for f in FIELDS})
    formula={f'{g}_{k}_{f}':{m+'_'+f:v for m,v in r.items()}
             for g,rows in spec.items() for k,r in rows.items() for f in FIELDS}
    all_rows=estimate(values,slots,formula,reps=reps)
    effects={}
    for g,group in spec.items():
        out={}
        for k,r in group.items():
            out[k]={f:all_rows[g+'_'+k+'_'+f] for f in FIELDS}
            assert sum(out[k][f]['net'] for f in ('clean','safety','timeout'))==0
            for f,entry in out[k].items():
                n=sum(coef*counts[m][f] for m,coef in r.items())
                assert n==entry['net']==sum(entry['by_task'])==sum(entry['by_bank'])
                assert abs(entry['macro']['pp']-100*n/slots.size)<1.e-10
        for f in FIELDS:
            nets={k:z[f]['net'] for k,z in out.items()}
            assert nets['native']==nets['scale_first']+nets['actor_second']
            if g!='official':
                assert nets['native']==nets['actor_first']+nets['scale_second']
                assert nets['interaction']==nets['scale_second']-nets['scale_first']
                assert nets['interaction']==nets['actor_second']-nets['actor_first']
        effects[g]=out
    return counts,effects


def run(root):
    p=Path('noiseModels63.json')
    proof=digest(p)
    spec=json.loads(p.read_bytes())
    assert spec==prepare(root)
    paths,meta=sources(root)
    states={m:load(f)['actor_state_dict'] for m,f in paths.items()}
    models={}
    for k in CROSS:
        file,sha,_=checkpoint(root,k,states,meta)
        assert spec['models'][k]['sha']==sha
        models[k]=(k,file)
    panel={}
    slots=rows=None
    reports={}
    for age in (58,59):
        raw,ids,h,d=load_panel(root,age*1000,'catalog')
        assert h==spec['source'][str(age)]
        prior=verify(d)
        if rows is None:
            rows=prior
            slots=ids
            check_slots(slots)
            panel['old']=raw[BASE]
            assert int((panel['old'][0]==0).sum())==100823
        else:
            assert rows==prior and np.array_equal(ids,slots) and np.array_equal(panel['old'],raw[BASE])
        reports[age]=d
        for label,m in (('w',meta['selected']),('u',CONTROL)):
            k=label+str(age)
            assert d['totals'][m+str(age)]['sha']==meta['sha'][k]
            panel[k]=raw[m]
    entries=[]
    data={k:[] for k in CROSS}
    for j,seed in enumerate(SEEDS):
        folder=root/'fiveBanks'/str(seed)
        assert digest(folder/'bank.pt')==BANKS[seed]
        entry,clean,ids=audit(folder,seed,models)
        assert {k:entry[k] for k in rows[j]}==rows[j] and np.array_equal(slots[j],ids)
        logs={}
        for k,(_,file) in models.items():
            row=entry['models'][k]
            logs[k]=five_log('original',k,seed,row,file,proof,folder)
            assert logs[k]['gpu']==spec['models'][k]['gpu'][j]
            assert row['sha']==spec['models'][k]['sha']
            data[k].append(lanes(folder/(k+'.json'),row,clean[k]))
        entries.append(dict(**entry,logs=logs))
    out=dict(manifest=STAMP,tasks=list(TASKS),order=list(CROSS),records=entries,
             trials=slots.size,slots=37530,totals=summary(entries,list(CROSS)),
             source=proof,choice=meta['choice'],selected=meta['selected'],bootstrap=5000)
    assert verify(out)==rows and digest(p)==proof
    panel.update({k:np.stack(v,axis=1) for k,v in data.items()})
    counts,effects=measure(panel,slots)
    for k in CROSS:
        x=out['totals'][k]
        assert x['success']==counts[k]['clean'] and sum(x['safety'])==counts[k]['safety']
        assert sum(x['timeout'])==counts[k]['timeout']
    comparison=reports[59]['pairs'][meta['selected']+'_minus_'+CONTROL]['outcomes']
    for field,v in comparison.items():
        x=effects['between']['native'][field]
        for key in ('macro','by_task','by_bank','net','won','lost'):
            assert x[key]==v[key]
    return dict(**out,counts=counts,effects=effects)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
