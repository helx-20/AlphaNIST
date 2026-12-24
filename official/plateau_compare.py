"""All paired contrasts use the same five tables, card sequence and resampled slots."""
from pathlib import Path
import json
import sys
import numpy as np
import torch

from common_outcomes import analyze,TYPES
from five_banks import BANKS
from five_development import audit,five_log,summary
from fixed_five import TASKS,STAMP,verify
from global_suite import lanes
from long_panel import indicators
from plateau_noise import MODELS,PAIRS,FILE,original,make,checkpoint,GPU
from replica_metric import check_slots
from state_risk import digest

PROOF='692e26c9385355f56f051e83c8f67db2d43fd483a3c4afa7b4997e32b7320f7c'
A,B,C,D=[s[0] for s in MODELS.values()]


def contrasts(full):
    before={'open':{C:1,A:-1},'end':{D:1,B:-1},'finish_change':{D:1,C:-1,B:-1,A:1},
            'early_finish':{B:1,A:-1},'late_finish':{D:1,C:-1}}
    if not full:
        return before
    x,y,z=PAIRS
    assert PAIRS=={x:(68,85),y:(84,85),z:(68,84)}
    add={'small':{y:1,x:-1},'large':{C:1,z:-1},
         'small_minus_large':{y:1,x:-1,C:-1,z:1},
         'early_swap':{x:1,z:-1},'late_swap':{y:1,C:-1},
         'late_network':{D:1,y:-1},'early_equal_large':{z:1,A:-1}}
    return dict(**add,**before)


def identities(rows):
    groups=[('end','open','finish_change'),('finish_change','late_finish','early_finish',-1)]
    if 'small' in rows:
        groups+=[('small','large','small_minus_large'),('small_minus_large','late_swap','early_swap',-1),
                 ('late_finish','late_swap','late_network'),('open','large','early_equal_large')]
    for t,p,q,*sign in groups:
        for f in TYPES:
            for k in ('net','by_bank','by_task'):
                left,right,out=[np.asarray(rows[x][f][k]) for x in (p,q,t)]
                np.testing.assert_array_equal(left+(sign[0] if sign else 1)*right,out)


def run(root,full):
    orig=original(root)
    rules=contrasts(full)
    ids={}
    old={}
    logs={}
    hashes={}
    sources={}
    for a,(key,path,d,z) in orig.items():
        ids[key]=(key,path)
        old[key]=z
        hashes[key]=d['sha']
        logs[key]=d['log']
        sources[MODELS[a][1]]=MODELS[a][2]
    if full:
        assert digest(FILE)==PROOF
        snap=json.loads(FILE.read_bytes())
        assert snap==make(root,False,orig)
        sources[FILE.name]=PROOF
        for k in PAIRS:
            ids[k]=(k,checkpoint(root,k))
            hashes[k]=snap['models'][k]['sha']
            logs[k]=PROOF
    assert len(set(hashes.values()))==len(ids)
    panels={m:[] for m in ids}
    records=[]
    slots=[]
    for i,(seed,stamp) in enumerate(BANKS.items()):
        folder=root/'fiveBanks'/str(seed)
        assert digest(folder/'bank.pt')==stamp
        rec,raw,slot=audit(folder,seed,ids)
        proof={}
        for m,(_,actor) in ids.items():
            row=rec['models'][m]
            assert row['sha']==hashes[m]
            proof[m]=five_log('original',m,seed,row,actor,logs[m],folder)
            assert proof[m]['gpu']==GPU[i]
            if m in old:
                ref=old[m]['records'][i]
                assert proof[m]==ref['logs'][m] and row==ref['models'][m]
            panels[m].append(lanes(folder/(m+'.json'),row,raw[m]))
        records.append(dict(**rec,logs=proof))
        slots.append(slot)
    slots=np.stack(slots)
    check_slots(slots)
    d=dict(machine='original',order=list(ids),inputs=sources,records=records,
           manifest=STAMP,trials=102400,slots=37530,tasks=list(TASKS),
           totals=summary(records,list(ids)),gpu=GPU)
    assert verify(d)==verify(old[D])
    data={k:indicators(*np.stack(y,axis=1)) for k,y in panels.items()}
    for m,t in d['totals'].items():
        assert t['by_task']==data[m]['clean'].sum((0,2)).tolist()
        if m in old:
            assert t==old[m]['totals'][m]
    result=analyze(data,slots,rules,5000)
    rows=result['contrasts']
    identities(rows)
    assert [rows[k]['clean']['net'] for k in ['open','end','finish_change']]==[212,6,-206]
    if full:
        prev=Path('plateauPrior85.json')
        d['inputs'][prev.name]=digest(prev)
        base=json.loads(prev.read_bytes())
        assert verify(base)==verify(d)
        for key,v in base['contrasts'].items():
            for f in TYPES:
                for field in ('net','by_task','by_bank'):
                    assert v[f][field]==rows[key][f][field]
            np.testing.assert_allclose(v['clean']['single'],rows[key]['clean']['single'],atol=1.e-10)
    counts={k:{f:int(y[f].sum()) for f in TYPES} for k,y in data.items()}
    return dict(**d,**result,counts=counts)


if __name__=='__main__':
    torch.set_num_threads(2)
    assert sys.argv[2] in ('prior','full')
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2]=='full'),indent=2,allow_nan=False))
