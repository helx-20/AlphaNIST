"""Rebuild original and 0.6-scale trajectories from immutable checkpoints and logs."""
from pathlib import Path
import json,sys

import numpy as np
import torch

import dose_source as dose
import sprint_noise as end
import probe_scale as extra
import sprint_panel as native
from probe_stats import analyze,ORDER,PAIRS,RESULTS,AGES,METHODS
from five_development import audit,five_log,summary
from fixed_five import TASKS,STAMP,verify
from global_suite import lanes
from long_panel import indicators
from replica_metric import check_slots
from state_risk import digest
from sprint_tasks import check as check_tasks

FILES={
    "sprintFull80.json": "5f6ea3707863f4b9b915b37ef0e3d299c86e9479f15e348e4d869dbe2abd2b2f",
    "sprintNoise80.json": "67c72b6d29a53a5f31b447e3749b04bee8f73f53424d70fffdc39aabdc278a67",
    "sprintTasks80.json": "33debe7331cfbf2de5dee3dd124919e6da0e3e1f4de200e6d3270b5825259969",
    "doseResult76.json": "4a26552ae3505164e90c6d21c88048f6bbce987b3d74ebb27976f4cc591c1169",
    "dose76base.json": "6e436a4df7cf97ba31fdc249a8880a90a13462a5db465b2cd74594954ae73d7b",
    "dose76last.json": "bd004b17e63a7253c9c5c75925efa945de9dadc47c79e2edb285d51ac3913e21",
    "sprintScale80.json": "cb51d346f0c754dc22a81aa2d51eb895713279a3c2a1f5815642b1e0a81b17fe",
    "probe76a.json": "e325063d733d54209f8a67de4da750892319479e99259aa53f148b45d16bfe3c",
    "probe76b.json": "5a117a3574d362558d24dcd5293fb2e8d3aebe781eb1b4f79539826e6ba20437",
    "probe76c.json": "9cbb6225fa0124c66ed168cd1191bb8d8f858dec7ed97b7e5ac1b9839f9d8f4f",
    "probe76d.json": "964795b2d1651432fccbb472ebe83fa15f1fa61de54e295c9ea469b54cb207b7"
}
KEYS={**extra.ACTIVE,**extra.KNOWN}
KEY={v:k for k,v in KEYS.items()}
assert len(KEY)==24 and tuple(METHODS)==native.ARMS and AGES==native.AGES
assert set(KEY)=={(m,t) for m in METHODS for t in AGES}
MARKERS=('PROBE_SCALE ','DOSE_76 ','SPRINT_SCALE ','MEAN_ACTIONS ')


def read(f):
    p=Path(f)
    assert digest(p)==FILES[p.name]==digest(extra.HERE/p.name)
    return json.loads(p.read_bytes())


def decode(k):
    if k in extra.ACTIVE:
        return extra,'PROBE_SCALE'
    if k==end.ID:
        return end,'SPRINT_SCALE'
    return dose,'DOSE_76'


def manifests(root,ref):
    rows={}
    inputs=None
    for src,stages in ((dose,('base','last')),(end,('sprint',)),(extra,tuple(extra.STAGES))):
        for stage in stages:
            f=end.FILE if src is end else src.metadata(stage)
            d=read(f)
            assert d==(end.make(root,False) if src is end else src.make(root,stage,False))
            assert d['n']==9600 and d['stage']==stage and d['seeds']==list(dose.SEEDS)
            assert digest(Path(src.__file__))==d['program'] and d['base']==extra.EVAL
            if inputs is None:
                inputs=d['inputs']
            assert d['inputs']==inputs
            models={end.ID:d} if src is end else d['models']
            for key,y in models.items():
                mod,marker=decode(key)
                assert src is mod and key not in rows and y['key']==key
                n=native.label(*KEYS[key])
                assert y['multiplier']==dose.MULT and y['name']==n and y['gpu']==dose.CARDS
                assert y['source']==ref['training'][n]['sha']==ref['totals'][n]['sha']
                path=src.path(root) if src is end else src.endpoint(root,key)
                assert y['sha']==digest(path)
                sign=f"{marker} {key} evaluate.py {d['program']} {stage} {dose.MULT}"
                rows[key]=(path,y['sha'],FILES[f.name],sign)
    assert set(rows)==set(KEYS)
    assert len({y[1] for y in rows.values()}|{ref['totals'][native.label(*t)]['sha'] for t in KEY})==48
    return rows


def confirm(lines,sign):
    assert [s for s in lines if s.startswith(MARKERS)]==[sign]


def scaled(root,rows,slots,refs):
    names=[KEY[m,t] for m in METHODS for t in AGES if KEY[m,t] in rows]
    assert len(names)==len(rows)
    actors={k:(k,rows[k][0]) for k in names}
    records=[]
    parts={k:[] for k in names}
    for i,(s,h) in enumerate(dose.BANKS.items()):
        folder=root/'fiveBanks'/str(s)
        assert s==dose.SEEDS[i] and digest(folder/'bank.pt')==h
        rec,raw,ids=audit(folder,s,actors)
        np.testing.assert_array_equal(slots[i],ids)
        logs={}
        for key in names:
            path,sha,token,sign=rows[key]
            y=rec['models'][key]
            assert y['sha']==sha
            logs[key]=five_log('original',key,s,y,path,token,folder)
            assert logs[key]['gpu']==dose.CARDS[i]
            confirm(Path(f'five-{key}-{s}.log').read_text().splitlines(),sign)
            if key in extra.KNOWN:
                rec0=refs[key]['records'][i]
                assert rec0['models'][key]==y and rec0['logs'][key]==logs[key]
            parts[key].append(lanes(folder/(key+'.json'),y,raw[key]))
        records.append(dict(**rec,logs=logs))
    report=dict(machine='original',order=names,manifest=STAMP,tasks=list(TASKS),
                slots=37530,trials=102400,devices=dose.CARDS,records=records,
                totals=summary(records,names),multiplier=dose.MULT)
    assert verify(report)==verify(refs[end.ID])
    for k,ref in refs.items():
        assert report['totals'][k]==ref['totals'][k]
    return report,{KEYS[k]:indicators(*np.stack(v,axis=1)) for k,v in parts.items()}


def check(a,base,tasks,prior):
    assert a['draws']==5000 and a['seed']==7341
    rows=a['supplement']['items']
    assert a['supplement']['family']==216==len(rows)
    def equal(k,old):
        for field in ('pp','se'):
            np.testing.assert_allclose(rows[k][field],old[field],atol=1e-11,rtol=1e-10)
    for u,v in PAIRS:
        for t in [*AGES,'mean','slope','shift']:
            equal(f'overall_{u}_{v}_native_{t}',base['stats']['items'][f'{u}_{v}_{t}'])
    for t in ('mean','slope','shift'):
        equal(f'rj45_sprint_plain_native_{t}',tasks['items'][f'rj45_clean_{t}'])
    for v in ('plain','price'):
        equal(f'overall_sprint_{v}_scaled_80',prior['stats']['rows'][v])
    assert tuple(map(tuple,a['order']))==ORDER
    assert a['primary']['family']==len(a['primary']['items'])==4
    for k,item in a['primary']['items'].items():
        equal(k,item)


def collect(root,control=False):
    base=read(extra.FULL)
    old=read('doseResult76.json')
    prior=read('sprintNoise80.json')
    tasks=read('sprintTasks80.json')
    assert verify(base)==verify(prior)==verify(old)
    assert tasks['source']==extra.SOURCE
    check_tasks(tasks,base)
    d,real,slots=native.collect(root,AGES)
    f=Path('sprintPrecision76.json')
    assert digest(f)==native.PRIOR
    d['files'][f.name]=native.PRIOR
    assert json.loads(json.dumps(d,allow_nan=False))=={k:v for k,v in base.items() if k not in ('pairs','stats')}
    check_slots(slots)
    specs=manifests(root,base)
    refs={k:(prior if k==end.ID else old) for k in extra.KNOWN}
    if control:
        specs={k:specs[k] for k in refs}
    report,other=scaled(root,specs,slots,refs)
    series={}
    for m,t in KEY:
        series['native',m,t]=real[m,t]
        if (m,t) in other:
            series['scaled',m,t]=other[m,t]
    return base,tasks,prior,report,slots,series


def run(root):
    base,tasks,prior,d,slots,series=collect(root)
    assert set(series)==set(ORDER)
    a=analyze(series,slots)
    check(a,base,tasks,prior)
    counts=np.asarray(a['counts'])
    for i,(mode,m,t) in enumerate(ORDER):
        row=base['totals'][native.label(m,t)] if mode=='native' else d['totals'][KEY[m,t]]
        for j,c in enumerate(('by_task','safety','timeout')):
            assert counts[j,:,i].tolist()==row[c]
    return dict(**d,files=FILES,gate=base['gate'],stats=a)


if __name__=='__main__':
    torch.set_num_threads(2)
    assert len(sys.argv)==2
    print(json.dumps(run(Path(sys.argv[1])),indent=1,allow_nan=False))
