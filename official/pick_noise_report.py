"""Re-open every evaluated network and all original five-bank outcomes before the paired analysis."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from pick_noise_source import (STAGES,CELLS,CARDS,SEEDS,PLAN,LOCK,STD,HERE,metadata,build,
                              endpoint,naming)
from pick_noise_stats import ORDER,estimate
from aim_teacher import record
from five_development import audit,five_log,summary
from five_banks import BANKS
from fixed_five import STAMP,TASKS,verify
from global_suite import batch
from replica_metric import check_slots
from state_risk import digest,load


def pack(root,stages):
    assert stages and len(set(stages))==len(stages) and set(stages)<=set(STAGES)
    files={'PICK_NOISE_CN.md':PLAN,'PICK_TRAIN_CN.md':LOCK}
    actors,hashes,proofs,tags,training,cache,scales={},{},{},{},{},{},{}
    for stage in stages:
        path=metadata(stage)
        files[path.name]=digest(path)
        assert files[path.name]==digest(HERE/path.name)
        meta=json.loads(path.read_bytes())
        assert meta==build(root,stage,False,cache)
        for name in STAGES[stage]:
            m,n,h,a=CELLS[name]
            actors[name]=(name,endpoint(root,name))
            hashes[name]=meta['models'][name]['sha']
            proofs[name]=files[path.name]
            tags[m+n+h,a]=name
    for (k,a),(file,d) in sorted(cache.items()):
        name=naming(k,a)
        actors[name]=(name,file)
        hashes[name]=d['sha']
        proofs[name]=d['log']
        scales[name]=load(file)['actor_state_dict'][STD].tolist()
        tags[k*3,a]=name
        training[name]=d
    order=[o for o in ORDER if o in tags]
    assert len(actors)==len(set(hashes.values()))==len(tags)==len(order)
    if len(stages)==len(STAGES):
        assert tuple(order)==ORDER
    names=[tags[r] for r in order]
    slots=[]
    outcomes=[]
    records=[]
    for j,(s,h) in enumerate(BANKS.items()):
        folder=root/'fiveBanks'/str(s)
        assert digest(folder/'bank.pt')==h and SEEDS[j]==s
        rec,_,ids=audit(folder,s,actors)
        logs={}
        ys=[]
        keys=None
        for name in names:
            row=rec['models'][name]
            assert row['sha']==hashes[name]
            logs[name]=five_log('original',name,s,row,actors[name][1],proofs[name],folder)
            assert logs[name]['gpu']==CARDS[j]
            y,keys=record(root,rec,name,keys)
            ys.append(y)
        np.testing.assert_array_equal(batch([v['slots'] for v in keys]),ids)
        records.append(dict(**rec,logs=logs))
        slots.append(ids)
        outcomes.append(np.stack(ys,-1))
    slots=np.stack(slots)
    check_slots(slots)
    y=np.stack(outcomes)
    totals=summary(records,names)
    for j,field in enumerate(('by_task','safety','timeout')):
        assert (y==j).sum((0,2)).T.tolist()==[totals[n][field] for n in names]
    original=dict(records=records,manifest=STAMP,slots=37530,trials=102400,order=names,totals=totals,tasks=list(TASKS))
    verify(original)
    return y,slots,dict(files=files,stages=stages,cell_order=order,native_scales=scales,training=training,**original)


def review(root,stage):
    assert stage in ('all',*STAGES)
    stages=list(STAGES) if stage=='all' else [stage]
    y,slots,basic=pack(root,stages)
    if stage!='all':
        return basic
    base={n:i for i,n in enumerate(basic['order'])}
    for s in STAGES:
        file=Path(f'pickNoiseCheck118{s}.json')
        basic['files'][file.name]=digest(file)
        z=json.loads(file.read_bytes())
        assert z['stages']==[s]
        assert all(basic['files'][k]==v for k,v in z['files'].items())
        assert all(basic['training'][k]==v for k,v in z['training'].items())
        assert set(STAGES[s])<=set(z['order']) and set(z['totals'])==set(z['order'])
        for k,cell in zip(z['order'],z['cell_order'],strict=True):
            assert tuple(cell)==ORDER[base[k]] and z['totals'][k]==basic['totals'][k]
            for fresh,prev in zip(basic['records'],z['records'],strict=True):
                assert all(fresh[t]==prev[t] for t in ('seed','bank','initial','slots'))
                assert fresh['models'][k]==prev['models'][k] and fresh['logs'][k]==prev['logs'][k]
    analysis=estimate(y,slots)
    src=Path("wpickFull86.json")
    assert digest(src)==digest(HERE/src.name)
    basic['files'][src.name]=digest(src)
    main=json.loads(src.read_bytes())
    for r in ('P','R'):
        for a in (85,86,'mean'):
            actual=analysis['items'][f'{r}_total_{a}']['pp']
            goal=main['items'][f'W_{r}_{a}']['pp']
            assert abs(actual-goal)<1e-10
    return dict(**basic,analysis=analysis)


if __name__=='__main__':
    assert len(sys.argv)==3
    torch.set_num_threads(2)
    print(json.dumps(review(Path(sys.argv[1]),sys.argv[2]),indent=2,allow_nan=False))
