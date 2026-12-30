"""Verify the four paired archive policies from raw original-bank evaluations, with no trial pruning."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

import force_panel as f
from reason_manifest import seal
import boost_source as boost
import return_source as deep

ARMS=('MR','CR','DR','XR')
BANKS=tuple(f.BANKS)
TWO=(2454100,2454300)
AGES=(86,88)


def group(age):
    assert type(age) is int and age in AGES
    return BANKS


def match(age,evidence,ref,prior):
    assert tuple(evidence)==ARMS
    assert [BANKS.index(x) for x in TWO]==[2,4]
    assert ref['at']==age*1000 and ref['trials']==102400 and ref['tasks']==list(f.TASKS)
    assert ref['reasons']['order']==list(f.ENDS)
    assert prior['at']==ref['at'] and prior['trials']==ref['trials'] and prior['tasks']==ref['tasks']
    assert prior['training'][deep.key(84,'backdeep',age)]==evidence['DR']
    for m in ('MR','CR'):
        assert ref['training'][f.at(age,m)[0]]==evidence[m]
    for k in ('sha','pilot','copies'):
        assert len({d[k] for d in evidence.values()})==4
    first=evidence['MR']
    assert first['parent']==ref['training'][f.BASE]['sha']
    for d in evidence.values():
        assert d['recovery'] is True and d['age']==1000*age
        assert d['parent']==first['parent'] and d['entropy_off']==0 and d['entropy_on']==(age-84)*1000
        assert [x[0] for x in d['first']]==[x[0] for x in first['first']]
        assert [x['at'] for x in d['changes']]==[t for t in (64000,128000) if t<=(age-84)*32000]
    b=evidence['XR']
    assert b['copies']==boost.DIGEST and b['dataset']=='boostback' and b['code']==boost.REV


def tables(x):
    assert x.ndim==4 and x.shape[0]==4 and x.shape[2]==5
    assert x.dtype.kind in 'ui' and x.min()>=0 and x.max()<6
    counts={m:f.counts(row).tolist() for m,row in zip(ARMS,x,strict=True)}
    by_bank={m:np.stack([(row==k).sum((1,2)) for k in range(6)],1).tolist()
             for m,row in zip(ARMS,x,strict=True)}
    trans={}
    for m,row in zip(ARMS[:-1],x[:-1],strict=True):
        paired=np.stack([np.bincount((r.astype(np.int64)*6+t).ravel(),minlength=36).reshape(6,6)
                         for r,t in zip(row.swapaxes(0,1),x[3].swapaxes(0,1),strict=True)])
        np.testing.assert_array_equal(paired.sum(2).T,counts[m])
        np.testing.assert_array_equal(paired.sum(1).T,counts['XR'])
        trans[m+'_to_XR']=paired.tolist()
    for m in ARMS:
        np.testing.assert_array_equal(np.sum(counts[m],1),np.sum(by_bank[m],0))
    return dict(counts=counts,by_bank=by_bank,transfers=trans)


def collect(root,age):
    banks=group(age)
    archive=Path(f'forcePoint{age}.json')
    ref=f.report(archive.name)
    clock=Path(f'clockPoint{age}.json')
    prior=f.report(clock.name)
    labels=[f.at(age,m) for m in ('MR','CR')]+[(deep.key(84,'backdeep',age),deep),
                                               (boost.key(84,'boostback',age),boost)]
    src={m:mod.source(root,n) for m,(n,mod) in zip(ARMS,labels,strict=True)}
    evidence={m:d for m,(_,d) in src.items()}
    match(age,evidence,ref,prior)
    models={n:(n,src[m][0]) for m,(n,_) in zip(ARMS,labels,strict=True)}
    records=[]
    rows=[]
    slots=[]
    for seed in banks:
        folder=root/'fiveBanks'/str(seed)
        assert f.digest(folder/'bank.pt')==f.BANKS[seed]
        rec,raw,index=f.audit(folder,seed,models)
        r=ref['records'][BANKS.index(seed)]
        other=prior['records'][BANKS.index(seed)]
        for key in ('bank','seed','initial','slots'):
            assert other[key]==r[key]==rec[key]
        block=[]
        logs={}
        for m,(n,mod) in zip(ARMS,labels,strict=True):
            proof=rec['models'][n]
            assert proof['sha']==evidence[m]['sha']
            logs[n]=f.five_log('original',n,seed,proof,src[m][0],evidence[m]['log'],folder)
            assert logs[n]['gpu']==mod.device(n,seed)==int(seed in TWO)
            if m!='XR':
                origin=other if m=='DR' else r
                assert proof==origin['models'][n] and logs[n]==origin['logs'][n]
            path=folder/(n+'.json')
            y,_=f.detail(path,proof,f.lanes(path,proof,raw[n]))
            block.append(y)
        records.append(dict(**rec,logs=logs))
        rows.append(np.stack(block))
        slots.append(index)
    x=np.stack(rows,axis=1)
    index=np.stack(slots)
    assert x.shape==(4,len(banks),5,4096) and x.shape[1:]==index.shape
    stats=tables(x)
    f.check_slots(index)
    for m in ('MR','CR'):
        assert stats['counts'][m]==ref['reasons']['counts'][m]
    totals=prior['totals'][labels[2][0]]
    dr=np.array(stats['counts']['DR'])
    assert dr[0].tolist()==totals['by_task'] and dr[1:5].sum(0).tolist()==totals['safety']
    assert dr[5].tolist()==totals['timeout']
    d=dict(at=1000*age,banks=banks,slots=37530,manifest=f.STAMP,trials=index.size,reference={archive.name:f.digest(archive),clock.name:f.digest(clock)},
           records=records,tasks=f.TASKS,training=evidence,**stats)
    return seal(d,ARMS,models),x,index


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(collect(Path(sys.argv[1]),int(sys.argv[2]))[0],indent=2,allow_nan=False))
