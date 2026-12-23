"""Keep the endpoint fixed. Pair the last three checkpoints on the same resampled slots."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from five_banks import OFFICIAL
from five_development import run as official
from fixed_five import STAMP, TASKS, SEEDS, verify
from global_suite import ARMS, run as suite
from long_panel import read_lanes, indicators
from search_scoring import contrasts
from state_risk import digest

AGES = (57000,58000,59000)
BASE = 'adaptive54'
FIELDS = ('clean','safety','timeout','by100')


def measure(panel, slots, pairs, reps=5000):
    """Evaluate each pre-specified contrast with one slot draw shared across all three times."""
    assert len(panel)==3 and len(pairs)==len(set(pairs)) and pairs
    assert all(set(d)==set(panel[0]) for d in panel)
    assert all(v.shape==(2,*slots.shape) for d in panel for v in d.values())
    metrics={m:{k:np.stack([indicators(*d[m])[k] for d in panel]).astype(np.int8)
                for k in FIELDS} for m in panel[0]}
    info={}
    for m,row in metrics.items():
        assert (row['clean']+row['safety']+row['timeout']==1).all()
        clean=row['clean']
        count=clean.sum((1,2,3))
        info[m]=dict(success=count.tolist(),mean_success=float(count.mean()),
                     mean_pct=float(clean.mean()*100),final_pct=float(clean[-1].mean()*100),
                     succeeded_in=np.bincount(clean.sum(0).ravel(),minlength=4).tolist())
    columns={}
    rows={}
    for a,b in pairs:
        assert a!=b
        label=b+'_minus_'+a
        assert label not in rows
        data={}
        for field in FIELDS:
            change=metrics[b][field]-metrics[a][field]
            net=change.sum((1,2,3))
            task=change.sum((1,3))
            bank=change.sum((2,3))
            assert np.array_equal(task.sum(1),net) and np.array_equal(bank.sum(1),net)
            data[field]=dict(net=net.tolist(),by_task=task.tolist(),by_table=bank.tolist(),
                             average_net=float(net.mean()),average_by_task=task.mean(0).tolist())
            if field=='clean':
                columns[label+'_last']=change[-1]
                columns[label+'_mean']=change.mean(0)
        assert not np.any(np.sum([v['net'] for k,v in data.items() if k!='by100'],axis=0))
        rows[label]=data
    ci=contrasts(np.stack(list(columns.values()),axis=-1),slots,list(columns),reps=reps)
    for label,data in rows.items():
        c=data['clean']
        for key,net in [('last',c['net'][-1]),('mean',c['average_net'])]:
            c[key]=ci[label+'_'+key]
            assert abs(c[key]['macro']['pp']-100*net/slots.size)<1.e-10
    return dict(reps=reps,totals=info,pairs=rows)


def load_panel(root,age,group):
    if group=='pool':
        source=Path(f'global{age//1000}both.json')
        report,raw,slots=suite(root,age)
        path=Path('officialFive.json')
        base=json.loads(path.read_bytes())
        assert verify(report)==verify(base) and base==official(root,55)
        start,ix=read_lanes(root,[base])
        assert np.array_equal(ix,slots) and base['totals']['official']['sha']==OFFICIAL
        raw[BASE]=start['official']
        report['start']=digest(path)
    else:
        assert group=='catalog'
        from catalog_suite import study
        source=Path(f'catalog{age//1000}.json')
        report,raw,slots=study(root,age)
    stored=json.loads(source.read_bytes())
    assert all(stored[k]==v for k,v in report.items())
    assert stored['closed_endpoint']==(age==59000)
    assert stored['at']==age and stored['manifest']==STAMP
    for m,row in raw.items():
        assert all(int(v.sum())==stored['counts'][m][k] for k,v in indicators(*row).items())
    return raw, slots, digest(source), stored


def run(root,group):
    rows=[load_panel(root,age,group) for age in AGES]
    raw,slots,proofs,stored=zip(*rows,strict=True)
    for i in (1,2):
        assert np.array_equal(slots[0],slots[i])
        assert np.array_equal(raw[0][BASE],raw[i][BASE])
    assert (raw[0][BASE][0]==0).sum()==100823 and (raw[2]['adaptive'][0]==0).sum()==100834
    pairs=[('poolplain','pooltree'),('flowplain','flowtree'),
           ('poolplain','flowplain'),('pooltree','flowtree')]
    if group=='catalog':
        pairs=[('flatplain',m) for m in raw[0] if m not in (BASE,'flatplain')]
        pairs.extend([('histplain','histtree'),('histplain','histlight'),('histtree','histlight'),
                      ('poolplain','histplain'),('pooltree','histtree')])
        extra=('histplain','histtree','histlight','flatplain')
    else:
        extra=ARMS
    pairs.extend((a,b) for a in (BASE,'adaptive') for b in extra)
    result=measure(raw,slots[0],pairs)
    for label,row in result['pairs'].items():
        for i,s in enumerate(stored):
            old=s['pairs'][label]['outcomes']['clean']
            assert row['clean']['net'][i]==old['net'] and row['clean']['by_task'][i]==old['by_task']
            if i==2:
                np.testing.assert_allclose(row['clean']['last']['macro']['interval'],old['macro']['interval'],
                                           atol=1.e-10,rtol=0)
    return dict(group=group,ages=list(AGES),endpoint=59000,parent=OFFICIAL,sources=list(proofs),
                observations=slots[0].size,distinct=37530,tables=list(SEEDS),tasks=list(TASKS),
                manifest=STAMP,**result)


if __name__=='__main__':
    assert len(sys.argv)==3
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2]),indent=2,allow_nan=False))
