"""Audit all extra model-bank pairs and link the 5 previously measured endpoints."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from dose_report import collect as collect_prior
from dose_source import STAGES as BASE_STAGES,CELLS as BASE_CELLS
from scale_path_source import source,value,metadata,make,endpoint,STAGES,CELLS,MULT,CARDS,HERE,SEEDS
from scale_path_stats import compute
from five_banks import BANKS
from five_development import audit,five_log,summary
from fixed_five import TASKS,STAMP,verify
from global_suite import lanes
from grow_progress import same
from long_panel import indicators
from replica_metric import check_slots
from state_risk import digest

PROGRAM='fbbc94b90602f99145503cd8d371d98d7e1d2b7be0f38e7dde7e42fd78211b1f'
PRIOR='4a26552ae3505164e90c6d21c88048f6bbce987b3d74ebb27976f4cc591c1169'


def report(n):
    k,m,a=source(n).parse(n)
    return Path(f'steady{k+4}plain{a}.json' if m=='plain' else f'renew{m}{a}.json')


def collect(root,stages):
    assert digest(HERE/'scale_path_source.py')==PROGRAM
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
                assert [l for l in lines if l.startswith(('SCALE_PATH ','MEAN_ACTIONS '))]==[
                    f'SCALE_PATH {n} evaluate.py {PROGRAM} {st} {MULT}']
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


def check_series(t,cells):
    assert set(t)==set(cells.values()) and len(t)==20
    assert len({x['sha'] for x in t.values()})==20
    at=lambda m,a:t[cells[f'z76{m}{a}']]
    for arm in 'rpq':
        for a in range(73,77 if arm=='q' else 81):
            x=at(arm,a)
            before=a<=76
            peer=at(arm,76 if before else 80)
            assert x['age']==1000*a and x['entropy_on']==(a-(72 if before else 76))*1000
            assert not x['entropy_off']
            for key in ('parent','first','initial','receipt','pilot'):
                assert x[key]==peer[key],(arm,a,key)
            if before:
                assert x['parent']==at('r',76)['parent']
                for key in ('first','initial'):
                    assert x[key][:2]==at('r',76)[key]
            else:
                assert x['parent']==at(arm,76)['sha']
            if arm=='p':
                for key in ('rule','limit','fit','center'):
                    assert x[key]==at('p',76)[key]
            if arm=='q':
                assert x['quad']['steps']==(a-72)*524288000


def run(root,stage):
    if stage!='all':
        assert stage in STAGES
        return collect(root,[stage])[0]
    d,y,slots=collect(root,list(STAGES))
    prior,x,s=collect_prior(root,list(BASE_STAGES))
    f=Path('doseResult76.json')
    assert digest(f)==PRIOR
    old=json.loads(f.read_bytes())
    assert all(value==old[key] for key,value in prior.items())
    assert verify(prior)==verify(d) and np.array_equal(slots,s)
    assert not x.keys()&y.keys() and len(x)+len(y)==40
    cells={**BASE_CELLS,**CELLS}
    t={**prior['training'],**d['training']}
    check_series(t,cells)
    totals={**prior['totals'],**d['totals']}
    assert len({v['sha'] for v in totals.values()})==40
    d.update(prior=PRIOR,cells=cells,combined=totals,analysis=compute({**x,**y},slots,cells))
    return d


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2]),indent=2,allow_nan=False))
