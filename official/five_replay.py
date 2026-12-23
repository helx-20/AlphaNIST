"""Reconstruct the five-table development summaries from the read-only mirror.

Checkpoints remain on the training host. Verify trial metadata against the
recorded training digests and recalculate clean counts, completion curves and
all paired intervals from the individual outcomes on the review host.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from five_banks import BANKS,BASE,EIGHT,source
from five_development import ARCHIVE,plan,summary,combine,BANK_MANIFEST,CONTROL_RECORD
from five_report import summarize
from five import TASKS
from actor_audit import exceed
from search_scoring import batch,expected,completion
from state_risk import digest,load


def record(root,wave,seed,m):
    stem=source(m)[0]
    if seed==8741:
        if m=='ordinary':
            return root/'revisit53',stem
        if wave in ARCHIVE:
            assert m==ARCHIVE[wave][0]
            return root/f'study{ARCHIVE[wave][1]}',stem
        if wave in (9,10,12):
            return root/f'study{wave+48}',stem
    directory=root/f'develop{9 if m=="ordinary" else wave}'
    return directory/'fiveBanks'/str(seed),m


def reconstruct(folder,key,bank,seed,stamp,sha,ids,tags,*,iteration=54000):
    assert iteration in range(54000,59001,1000)
    p=folder/(key+'.json')
    doc=json.loads(p.read_bytes())
    assert digest(p)==stamp
    assert doc['bank']==BANKS[seed] and doc['info']==bank['info']
    assert doc['horizon_steps']==375 and doc['quick_per_task']==4096
    totals=summarize(doc)
    assert totals==json.loads((folder/(key+'-summary.json')).read_bytes())
    rows=doc['trials']
    assert len(rows)==8
    for j,v in enumerate(rows):
        assert v['seed']==seed+j and v['factor']==.9 and v['excluded']==0
        assert v['sha']==sha and v['model']==f'model_{iteration}.pt'
        assert v['lane']==list(range(2560)) and v['slots']==ids[j] and v['tag']==tags[j]
        assert len(v['task'])==len(v['length'])==2560 and len(bytes.fromhex(v['initial']))==32
    sign=[(r['initial'],r['task'],r['names']) for r in rows]
    flags=np.array([r['outcome'] for r in rows])
    assert flags.shape==(8,2560,5) and np.isin(flags,[0,1]).all()
    t=np.array([r['length'] for r in rows])
    bad=flags[...,:3].any(-1)
    clean=~bad&(flags[...,3]==1)
    late=~bad&~clean
    assert np.all(flags[...,4][late]==1) and np.all(t[late]==375)
    y=batch(clean).astype(np.int8)
    meta=exceed(rows)
    assert meta['actions']==int(t.sum())
    row=dict(sha=sha,record=stamp,success=int(y.sum()),macro=float(y.mean()),by_task=y.sum(1).tolist(),
             safety=batch(bad).sum(1).tolist(),timeout=batch(late).sum(1).tolist(),
             completed_by=completion(clean,t),actions=meta['actions'],over_cap=meta['over_09'],
             common_limit_rate=meta['over_09']/meta['actions'],mean_success_steps=float(t[clean].mean()))
    assert row['by_task']==[totals['tasks'][k]['success'] for k in TASKS]
    return row,y,sign


def check(root,wave):
    folder=root/'transport50'/'review'
    p=folder/f'develop{wave}'/f'develop{wave}.json'
    r=json.loads(p.read_bytes())
    machine,order=plan(wave)
    assert machine==r['machine']=='eight' and wave==r['wave'] and r['order']==order
    assert list(TASKS)==r['tasks'] and r['reference']==order[0]=='ordinary'
    assert r['manifest']==BANK_MANIFEST and r['trials']==102400 and r['slots']==37530
    assert list(BANKS)==[x['seed'] for x in r['records']]
    assert set(r['training'])==set(order)
    for m in order:
        stem=source(m)[0]
        path=folder/(stem+'.json')
        a=json.loads(path.read_bytes())
        b=r['training'][m]
        assert a['start']==BASE and a['total']['steps']==262144000 and a['entropy']==a['solver_faults']==0
        assert a['name']==m and a['model']['sha']==b['sha']
        assert digest(folder/(stem+'.log'))==a['log']==b['log']
        assert [q['seed'] for q in a['ranks']]==[66,67]
        if m=='ordinary':
            assert b['sha']==EIGHT
        else:
            assert digest(path)==b['training']
    assert len({b['sha'] for b in r['training'].values()})==len(order)
    ys=[]
    slots=[]
    for item in r['records']:
        seed=item['seed']
        path=root/'fiveBanks'/str(seed)/'bank.pt'
        assert digest(path)==BANKS[seed]==item['bank']
        bank=load(path)
        cells=bank['cells'].long()
        ids=[expected(cells,seed+j) for j in range(8)]
        tags=(cells[torch.tensor(ids)]//5).tolist()
        slots.append(batch(ids))
        assert item['slots']==[len(np.unique(s)) for s in slots[-1]]
        assert set(item['models'])==set(order)
        sign=None
        y={}
        must_log=set()
        for m in order:
            dest,key=record(folder,wave,seed,m)
            row=item['models'][m]
            sha=r['training'][m]['sha']
            if seed==8741 and m=='ordinary':
                assert row['record']==CONTROL_RECORD['eight']
            if dest.parent.name=='fiveBanks':
                must_log.add(m)
                log=dest.parents[1]/f'five-{m}-{seed}.log'
                files=item['logs'][m]
                assert digest(log)==files['log'] and digest(dest/(key+'-summary.json'))==files['summary']
                assert files['gpu'] in range(8)
                lines=log.read_text().splitlines()
                assert f'EVAL_VERIFIED five-{m}-{seed} {files["gpu"]}' in lines
                assert sum(q.startswith('EVAL_DONE 2560 ') for q in lines)==8
            got,y[m],fresh=reconstruct(dest,key,bank,seed,row['record'],sha,ids,tags)
            assert got==row
            if sign is None:
                sign=fresh
            assert sign==fresh and item['initial']==[x[0] for x in fresh]
        assert set(item['logs'])==must_log
        ys.append(y)
    assert sum(sum(x['slots']) for x in r['records'])==37530
    assert r['totals']==summary(r['records'],order)
    assert r['contrasts']==combine(ys,slots,order,'ordinary',order[1:])
    return digest(p)


if __name__=='__main__':
    print('FIVE_REPLAY_OK',check(Path(sys.argv[1]),int(sys.argv[2])))
