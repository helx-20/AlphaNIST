"""Paired clean outcomes on two fresh training pairs, using one shared draw of the start slots."""
from hashlib import sha256
import json
import re

import numpy as np

from fixed_five import verify, SEEDS, STAMP, TASKS
from five_banks import OFFICIAL
from search_scoring import contrasts


def label(method,seed,age):
    assert age in (57000,58000,59000)
    return f'{method}s{seed}u{age//1000}'


def outcome(y,slots,reps=5000):
    """axis 0 is seed pair, axis 1 is [control, selected]; the last axes index table, task and lane."""
    assert y.dtype==np.bool_ and y.shape==(2,2,*slots.shape) and slots.shape[:2]==(5,5)
    assert slots.dtype.kind in 'iu' and slots.min()>=0
    z=y[:,1].astype(np.int8)-y[:,0].astype(np.int8)
    joint=np.stack([z[0],z[1],z.mean(0)],axis=-1)
    ci=contrasts(joint,slots,['a','b','mean'],reps=reps)
    results=[]
    for i,key in enumerate(('a','b')):
        n=int(z[i].sum())
        assert abs(ci[key]['macro']['pp']-100*n/slots.size)<1.e-10
        results.append(dict(control=int(y[i,0].sum()),candidate=int(y[i,1].sum()),net=n,
                            won=int((z[i]>0).sum()),lost=int((z[i]<0).sum()),
                            by_task=z[i].sum((0,2)).tolist(),by_bank=z[i].sum((1,2)).tolist(),ci=ci[key]))
    assert abs(ci['mean']['macro']['pp']-100*z.mean())<1.e-10
    return dict(pairs=results,average=float(z.sum()/2),ci=ci['mean'],reps=reps,
                passed=all(d['net']>0 for d in results) and ci['mean']['macro']['interval'][0]>0)


def check_slots(slots):
    assert slots.shape==(5,5,4096) and slots.dtype==np.int64
    assert sha256(slots.astype('<i8').tobytes()).hexdigest()==(
        '371bec61278c10f06517d35c38370923373863fb37fdcc6d03f62bcca7b38fa3')


def evidence(file,report,s,names):
    """Rebuild a comparison from the private successful-lane masks before accepting an aggregate."""
    assert file.is_file() and sha256(file.read_bytes()).hexdigest()==report['proof']
    assert report['machine']=='original' and report['at']==59000 and report['parent']==OFFICIAL
    assert report['order']==names and report['seeds']==list(s)
    assert report['tasks']==list(TASKS) and report['manifest']==STAMP
    rows=verify(report)
    assert set(report['training'])==set(names)
    for j,key in enumerate(names):
        t=report['training'][key]
        assert t['choice']==report['choice'] and t['round']==report['round']
        assert t['method']==(report['control'] if j%2==0 else report['selected'])
        assert t['seed']==s[j//2] and t['age']==59000 and t['parent']==OFFICIAL
        assert t['entropy_on']==4000 and t['entropy_off']==1000
        assert t['sha']==report['totals'][key]['sha']
    with np.load(file,allow_pickle=False) as data:
        assert set(data.files)=={'slots','clean','binding'}
        slots=data['slots']
        clean=data['clean']
        check_slots(slots)
        assert clean.shape==(2,2,5,5,4096) and clean.dtype==np.bool_
        signed=binding(report)
        assert data['binding'].item()==signed
    for i,row in enumerate(rows):
        assert row['seed']==SEEDS[i] and row['slots']==[len(np.unique(t)) for t in slots[i]]
        for j,key in enumerate(names):
            part=report['records'][i]['models'][key]
            assert part['by_task']==clean[j//2,j%2,i].sum(1).tolist()
            assert report['training'][key]['sha']==part['sha']
    return outcome(clean,slots)


def binding(report):
    return sha256(json.dumps({k:report[k] for k in ('choice','selected','round','order','records','training')},
                             sort_keys=True,allow_nan=False).encode()).hexdigest()


def first_pass(report_file,expected,choice,winner,pair):
    assert report_file.is_file() and re.fullmatch('[a-f0-9]{64}',expected)
    raw=report_file.read_bytes()
    assert sha256(raw).hexdigest()==expected
    report=json.loads(raw)
    assert report['round']==1 and report['choice']==choice and report['selected']==winner
    assert report['control']=='flatplain' and report['passed'] is True
    keys=[label(k,s,59000) for s in pair for k in ('flatplain',winner)]
    summary=evidence(report_file.with_suffix('.npz'),report,pair,keys)
    assert summary==report['effect'] and summary['passed'] is True
    return True
