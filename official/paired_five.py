"""Paired success difference (second minus first), resampling slots within task."""
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np


def reason(flags):
    # Exclusive reporting priority only. Simultaneous safety flags override success.
    for name,flag in zip(('speed','contact','bounds','success','timeout'),flags,strict=True):
        if flag:
            return name
    raise ValueError('missing termination')


def compare(a,b):
    assert a['bank']==b['bank'] and a['info']==b['info']
    tasks=a['info']['tasks']
    assert len(tasks)==5 and len(a['trials'])==64
    counts=[Counter(),Counter()]
    groups=[{} for _ in tasks]
    for x,y in zip(a['trials'],b['trials'],strict=True):
        assert x['seed']==y['seed']
        assert x['flags']==y['flags']==['abnormal','assembly_contact_force','oob','success','time_out']
        assert x['lane']==y['lane']==list(range(2560)) and x['slots']==y['slots'] and x['tag']==y['tag']
        for j,(slot,x0,y0) in enumerate(zip(x['slots'],x['outcome'],y['outcome'],strict=True)):
            u,v=reason(x0),reason(y0)
            counts[0][u]+=1
            counts[1][v]+=1
            rec=groups[j//512].setdefault(slot,[0,0])
            rec[0]+=int(v=='success')-int(u=='success')
            rec[1]+=1
    rng=np.random.default_rng(754)
    curves=[]
    delta=[]
    for group in groups:
        z=np.array(list(group.values()))
        assert z[:,1].sum()==32768
        delta.append(z[:,0].sum()/32768)
        blocks=[]
        for _ in range(50):
            totals=z[rng.integers(len(z),size=(100,len(z)))].sum(axis=1)
            blocks.extend(totals[:,0]/totals[:,1])
        curves.append(blocks)
    return dict(bank=a['bank'],counts=counts,slots=[len(g) for g in groups],
                delta=dict(zip(tasks,delta)),macro_delta=float(np.mean(delta)),
                slot_bootstrap95=np.quantile(np.mean(curves,axis=0),[.025,.975]).tolist())


if __name__=='__main__':
    print(json.dumps(compare(*(json.loads(Path(p).read_text()) for p in sys.argv[1:])),indent=2))
