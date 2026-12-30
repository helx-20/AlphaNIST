"""Recheck the four archive-policy controls and add both adaptive clocks."""
import json,sys
from pathlib import Path
import numpy as np
import torch
import four_panel as core
import flex_source as flex
from four_panel import AGES,BANKS,TWO,f,fast
from reason_manifest import seal,verify_reasons

ARMS=core.ARMS+('A','XA')


def match(age,ev,base,prior):
    assert age in AGES and type(age) is int
    assert base['at']==prior['at']==age*1000 and tuple(ev)==ARMS
    assert list(base['codes'])==list(core.ARMS)
    for name in core.ARMS:
        assert ev[name]==base['training'][name]
    assert ev['A']==prior['training'][fast.key(84,'stepwise',age)]
    assert ev['A']['adaptive'] is True and ev['F']['adaptive'] is False
    assert ev['A']['copies']==ev['F']['copies']==ev['DR']['copies']!=flex.DIGEST
    assert ev['XA']['copies']==ev['X4']['copies']==ev['XR']['copies']==flex.DIGEST
    assert ev['XA']['code']==flex.REV and ev['XA']['dataset']=='boostflex'
    for field in ('sha','pilot'):
        assert len({x[field] for x in ev.values()})==len(ARMS)
    x=ev['DR']
    for v in ev.values():
        assert v['parent']==x['parent'] and v['recovery'] is True
        assert v['age']==age*1000 and v['entropy_off']==0 and v['entropy_on']==(age-84)*1000
        assert [i[0] for i in v['first']]==[i[0] for i in x['first']]
        assert [z['at'] for z in v['changes']]==[s for s in (64000,128000) if s<=(age-84)*32000]


def tables(x):
    assert x.shape[:3]==(6,5,5) and x.dtype.kind in 'iu' and x.min()>=0 and x.max()<6
    counts={m:f.counts(u).tolist() for m,u in zip(ARMS,x,strict=True)}
    banks={m:np.stack([(u==k).sum((1,2)) for k in range(6)],1).tolist() for m,u in zip(ARMS,x,strict=True)}
    trans={}
    for m,u in zip(ARMS[:-1],x[:-1],strict=True):
        b=np.stack([np.bincount((a.astype(np.int64)*6+c).ravel(),minlength=36).reshape(6,6)
                    for a,c in zip(u.swapaxes(0,1),x[-1].swapaxes(0,1),strict=True)])
        np.testing.assert_array_equal(b.sum(2).T,counts[m])
        np.testing.assert_array_equal(b.sum(1).T,counts['XA'])
        trans[m+'_to_XA']=b.tolist()
    return dict(counts=counts,by_bank=banks,transfers=trans)


def collect(root,age):
    assert age in AGES
    first,x,slots=core.collect(root,age)
    archive=Path(f'fourPoint{age}.json')
    base=verify_reasons(f.report(archive.name))
    assert json.loads(json.dumps(first))==base
    clock=Path(f'clockPoint{age}.json')
    prior=f.report(clock.name)
    labels=[(mod.key(84,tag,age),mod) for mod,tag in ((fast,'stepwise'),(flex,'boostflex'))]
    found={m:mod.source(root,n) for m,(n,mod) in zip(ARMS[-2:],labels,strict=True)}
    ev=dict(base['training'],**{m:a[1] for m,a in found.items()})
    match(age,ev,base,prior)
    models={n:(n,found[m][0]) for m,(n,_) in zip(ARMS[-2:],labels,strict=True)}
    names=base['order']+list(models)
    records=[]
    more=[]
    for j,seed in enumerate(BANKS):
        folder=root/'fiveBanks'/str(seed)
        assert f.digest(folder/'bank.pt')==f.BANKS[seed]
        rec,raw,index=f.audit(folder,seed,models)
        r=base['records'][j]
        prev=prior['records'][j]
        for key in ('bank','seed','initial','slots'):
            assert prev[key]==r[key]==rec[key]
        np.testing.assert_array_equal(slots[j],index)
        logs={}
        block=[]
        for m,(n,mod) in zip(ARMS[-2:],labels,strict=True):
            proof=rec['models'][n]
            assert proof['sha']==ev[m]['sha']
            logs[n]=f.five_log('original',n,seed,proof,found[m][0],ev[m]['log'],folder)
            assert logs[n]['gpu']==mod.device(n,seed)==int(seed in TWO)
            if m=='A':
                assert proof==prev['models'][n] and logs[n]==prev['logs'][n]
            path=folder/(n+'.json')
            y,_=f.detail(path,proof,f.lanes(path,proof,raw[n]))
            block.append(y)
        more.append(np.stack(block))
        records.append(dict(r,models={**r['models'],**rec['models']},logs={**r['logs'],**logs}))
    full=np.concatenate([x,np.stack(more,axis=1)])
    assert full.shape==(len(ARMS),5,5,4096)
    stats=tables(full)
    for code in core.ARMS:
        for field in ('counts','by_bank'):
            assert stats[field][code]==base[field][code]
    d=dict(at=age*1000,banks=BANKS,slots=37530,manifest=f.STAMP,trials=slots.size,
           reference={archive.name:f.digest(archive),clock.name:f.digest(clock)},records=records,
           tasks=f.TASKS,training=ev,**stats)
    data=seal(d,ARMS,names)
    assert data['totals'][names[-2]]==prior['totals'][names[-2]]
    return data,full,slots


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(collect(Path(sys.argv[1]),int(sys.argv[2]))[0],indent=2,allow_nan=False))
