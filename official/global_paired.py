"""Replay mixed-task outcomes on the original machine, with the same published fixed suite."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from five_banks import BANKS
from five_development import summary
from five_replay import reconstruct
from fixed_five import SEEDS,STAMP,TASKS,verify
from global_suite import ARMS,training
from long_paired import validate_rolling,recover
from long_panel import indicators
from refresh_endpoint import compare
from search_scoring import expected,batch
from slowdown import outcomes
from state_risk import digest,load


REFERENCES=('rolling54','ordinary','weaklong')


def replay(root,folder):
    path=folder/'globalSuite62.json'
    data=json.loads(path.read_bytes())
    manifest=verify(data)
    assert data['machine']=='eight' and data['order']==list(ARMS)
    assert data['totals']==summary(data['records'],ARMS)
    assert data['pair']==digest(folder/'poolPair1000.json')
    arrays={}
    result={}
    signatures={}
    for k in ARMS:
        _,sha,log=training(folder,k)
        assert data['training'][k]==dict(sha=sha,log=log)
        parts=[]
        slots=[]
        for row,seed in zip(data['records'],SEEDS,strict=True):
            source=root/'fiveBanks'/str(seed)/'bank.pt'
            assert digest(source)==BANKS[seed]
            bank=load(source)
            cells=bank['cells'].long()
            ids=[expected(cells,seed+i) for i in range(8)]
            tags=(cells[torch.tensor(ids)]//5).tolist()
            slots.append(batch(ids))
            part=row['models'][k]
            directory=folder/'fiveBanks'/str(seed)
            item,binary,sign=reconstruct(directory,k,bank,seed,part['record'],sha,ids,tags)
            assert item==part and [a[0] for a in sign]==row['initial']
            assert signatures.setdefault(seed,sign)==sign
            for _,task,names in sign:
                assert task==[names.index(v) for v in TASKS for _ in range(512)]
            assert digest(directory/(k+'-summary.json'))==row['logs'][k]['summary']
            assert digest(folder/f'five-{k}-{seed}.log')==row['logs'][k]['log']
            a=json.loads((directory/(k+'.json')).read_bytes())['trials']
            length=np.array([x['length'] for x in a])
            y,_=outcomes(np.array([x['outcome'] for x in a]),length)
            labels,t=batch(y),batch(length)
            assert np.array_equal(labels==0,binary)
            for limit in (100,200,350,375):
                assert ((labels==0)&(t<=limit)).sum(1).tolist()==part['completed_by'][str(limit)]
            parts.append(np.stack((labels,t)))
        arrays[k]=np.stack(parts,axis=1)
        result[k]=data['totals'][k]
    return manifest,arrays,result,np.stack(slots)


def analysis(panel,slots,reps=5000):
    assert set(panel)==set(ARMS+REFERENCES)
    counts={m:{k:int(v.sum()) for k,v in indicators(*a).items()} for m,a in panel.items()}
    primary=ARMS[1]+'_minus_'+ARMS[0]
    pairs={}
    for ref,m in [(ARMS[0],ARMS[1])]+[(r,a) for r in REFERENCES for a in ARMS]:
        row=compare(panel,slots,ref,m,reps)
        assert all(z['net']==counts[m][k]-counts[ref][k] for k,z in row['outcomes'].items())
        pairs[m+'_minus_'+ref]=row
    for ref in REFERENCES:
        a,b=(pairs[m+'_minus_'+ref] for m in ARMS)
        for k,v in pairs[primary]['outcomes'].items():
            assert v['net']==b['outcomes'][k]['net']-a['outcomes'][k]['net']
    return dict(primary=primary,counts=counts,pairs=pairs)


def run(root):
    review=root/'transport50'/'review'
    folder=review/'global62'
    manifest,arrays,totals,slots=replay(root,folder)
    p=review/'rolling61'/'rollingSuite61.json'
    d=json.loads(p.read_bytes())
    assert manifest==verify(d)
    proof=validate_rolling(root,d)
    earlier,ids=recover(root,d,'rolling')
    assert np.array_equal(slots,ids)
    arrays.update({k:earlier[k] for k in REFERENCES})
    totals.update({k:d['totals'][k] for k in REFERENCES})
    out=analysis(arrays,slots)
    assert all(out['counts'][k]['clean']==v['success'] for k,v in totals.items())
    return dict(tasks=list(TASKS),banks=list(SEEDS),manifest=STAMP,trials=slots.size,
                rolling_training=proof,rolling_suite=digest(p),training=digest(folder/'poolPair1000.json'),
                evaluation=digest(folder/'globalSuite62.json'),**out)


if __name__=='__main__':
    assert len(sys.argv)==2
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
