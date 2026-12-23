"""Replay reset allocation on each completed historical risk window. No policy update."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from memory_replay import estimates,group,metrics
from online_starts import propose,SPAN,HALF,CAP
from risk_bands import reference,groups,checksum
from search_trial import Trial,SAFETY
from state_risk import digest,load


ORDER=('bandtotal','bandfloor','bandlimit')


def describe(p,law,g,task,big,raw,counts):
    """All shares refer to draws at a reset, before charging their length."""
    r=law/p
    bands=np.bincount(g,weights=law,minlength=6)
    np.testing.assert_allclose(np.bincount(task,weights=law),.2,rtol=0.,atol=1e-13)
    assert np.all((r>=.5-1.e-12)&np.isfinite(r))
    return dict(bands=bands.tolist(),max_q_over_p=float(r.max()),min_q_over_p=float(r.min()),
                at_floor=float(p[r<=.5+1.e-12].sum()),extreme_share=float(law[big].sum()),
                totals=metrics(p,raw,law,counts).tolist())


def replay(record,ref,actual):
    d=load(record)
    assert d['bank']==ref['bank'] and d['seed']==ref['seed'] and d['ticks']==32000
    cells=d['slots']['cells']
    n=len(cells)
    labels=cells.numpy().astype(np.int64)
    task=labels%5
    assert n==8192 and np.all((labels>=0)&(labels<35))
    a=d['draw_summary']
    assert a['proposal']==actual and a['half']==HALF and a['mix']==.5
    info=a['band_info']
    assert info['model']==SAFETY and info['bank']==d['bank'] and info['seed']==d['seed']
    for val,tag in (('features','feature_sha'),('groups','group_sha'),('probabilities','probability_sha')):
        assert checksum(info[val])==ref['band'][tag]==info[tag]
    for name in ORDER:
        assert torch.equal(info['groups'],groups(cells,info['probabilities'],name))
    g=info['groups'].numpy()
    bounds=[0,*range(SPAN+CAP,d['ticks']+2,SPAN)]
    assert a['boundaries']==bounds and len(bounds)==20
    end,_,slot,length,result,bits,_=a['rows'].numpy().T
    start=end-length
    assert start.min()==0 and length.sum()==4096*d['ticks']
    p=.2/np.bincount(task)[task]
    laws=a['laws'].numpy()
    assert laws.shape==(20,n)
    np.testing.assert_allclose(laws[0],p,rtol=1.e-13,atol=1.e-16)
    # Use the exact Torch target used in training for bound and bit checks.
    p=laws[0]
    index=np.searchsorted(bounds,start,side='right')-1
    np.testing.assert_array_equal((p[slot]/laws[index,slot]).astype(np.float32),bits.view(np.float32))
    hist=np.zeros((n,3))
    windows=[]
    for j,first in enumerate(bounds[1:],1):
        train=(start>=(j-1)*SPAN)&(start<j*SPAN)
        assert end[train].max()<first
        hist*=2**(-SPAN/HALF)
        hist+=group(slot[train],length[train],result[train],n)
        later=(index==j)&(start<=d['ticks']-CAP)
        assert later.any() and start[later].min()>=first
        counts=group(slot[later],length[later],result[later],n)
        tables={}
        for m in ORDER:
            q=propose(cells,torch.from_numpy(hist),m,info).numpy()
            np.testing.assert_allclose(q,reference(labels,hist,m,info),rtol=1.e-12,atol=1.e-15)
            tables[m]=q
        np.testing.assert_allclose(tables[actual],laws[j],rtol=1.e-12,atol=1.e-15)
        assert (tables['bandlimit']<=4*p).all()
        big=tables['bandfloor']>4*p
        tv={ma+'_'+mb:float(abs(tables[ma]-tables[mb]).sum()*.5)
            for i,ma in enumerate(ORDER) for mb in ORDER[i+1:]}
        arms={m:describe(p,q,g,task,big,laws[j],counts) for m,q in tables.items()}
        np.testing.assert_allclose(arms[actual]['totals'][:2],counts.sum(0)[1:],rtol=1.e-12)
        windows.append(dict(first=first,steps=int(counts[:,0].sum()),extreme_slots=int(big.sum()),
                            target_mass_above_four=float(p[big].sum()),tv=tv,allocation=arms))
    return dict(seed=d['seed'],record=ref['record'],bank=d['bank'],windows=windows)


def summary(windows):
    def mean(key):
        return float(np.mean([key(x) for x in windows]))
    result={}
    for m in ORDER:
        rows=[x['allocation'][m] for x in windows]
        result[m]=dict(bands=np.mean([q['bands'] for q in rows],0).tolist(),
                       max_q_over_p=max(q['max_q_over_p'] for q in rows),
                       extreme_share=float(np.mean([q['extreme_share'] for q in rows])),
                       at_floor=float(np.mean([q['at_floor'] for q in rows])),
                       projected=estimates(np.sum([q['totals'] for q in rows],0)))
    return dict(windows=len(windows),steps=sum(q['steps'] for q in windows),
                extreme_target=mean(lambda x:x['target_mass_above_four']),extreme_slot_fraction=mean(lambda x:x['extreme_slots']/8192),
                tv={pair:mean(lambda x:x['tv'][pair]) for pair in windows[0]['tv']},result=result)


def run(root):
    torch.set_num_threads(1)
    base=Trial('bandtotal',66,1000)
    folder=root/'transport50'/'review'
    src=folder/(base.stem+'.json')
    expected=json.loads((Path(__file__).parent/'develop9.json').read_bytes())['training']['bandtotal']
    report=json.loads(src.read_bytes())
    assert digest(src)==expected['training'] and report['model']['sha']==expected['sha']
    assert report['stem']==base.stem and report['name']==base.name
    records=[]
    for seed,ref in zip(base.seeds,report['ranks'],strict=True):
        path=base.folder(folder/'bandSlots53'/'target20')/f'control-{seed}.pt'
        assert ref['seed']==seed and digest(path)==ref['record']
        records.append(replay(path,ref,base.name))
    combined=[row for rec in records for row in rec['windows']]
    return dict(order=ORDER,diagnostic_only=True,source=digest(src),summary=summary(combined),workers=records)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
