"""Disentangle changed integer multiplicities and risk normalization before training XR."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from force_forward import (profiles,collect,load_future,digest,fingerprint,probability,
                           signature,OLD,FORCE,PINS,HISTORY,checked,OUTCOMES)

STARTS={'dense97mildbag':OLD,'force105starts':FORCE,
        'dense97deepbag':'3be89f166559068d3812287e627562a21b15664363097e6bac4682023100645d',
        'boost105starts':'a466e7c8b41a827ef6576c9e6c7857b9209abfa25f7f1a3eab899ef26543a56e'}


def buckets(copies):
    u=copies[1]-copies[0]
    v=copies[3]-copies[2]
    return dict(common=(u*v>0),new=(u==0)&(v!=0),old=(u!=0)&(v==0),
                reverse=(u*v<0),same=(u==0)&(v==0))


def terms(copies,risk,q):
    freq=copies/copies.sum(1,keepdims=True)
    inv=1/(freq@risk)
    raw=.5*(freq[1]-freq[0])*(1+risk*inv.mean())
    scale=.25*(freq[1]+freq[0])*risk*(inv[1]-inv[0])
    np.testing.assert_allclose(raw+scale,q[1]-q[0],atol=5e-17,rtol=5e-13)
    return raw,scale


def run(root):
    _,cells,_=collect(root,80)
    b,x,_=collect(root,84)
    np.testing.assert_array_equal(cells,x)
    task=cells%5
    risk=checked(root/b['job']/'risk-128000.pt',b['risk'])['scores']
    assert fingerprint([risk])==b['scores']
    risk=risk.numpy()
    data=[]
    for f,h in STARTS.items():
        path=Path(f+'.json')
        assert digest(path)==h
        entry=json.loads(path.read_bytes())
        c=np.asarray(entry['copies'],dtype=np.int64)
        assert c.min()==1 and signature(c)==entry['array']
        p,q=probability(task,risk,c)
        assert fingerprint([torch.from_numpy(z) for z in (p,q)])==entry['table']
        data.append((c,p,q))
    c,p,q=[np.stack(v) for v in zip(*data,strict=True)]
    assert c.sum(1).tolist()==[524288,524288,2097152,2097152]
    for row in c:
        np.testing.assert_array_equal(np.bincount(task,row),(row.sum()/len(row))*np.bincount(task))
    masks=buckets(c)
    np.testing.assert_array_equal(sum(masks.values()),np.ones(c.shape[1]))
    coverage={}
    for k,mask in masks.items():
        coverage[k]=dict(n=int(mask.sum()),tasks=np.bincount(task[mask],minlength=5).tolist(),
                         amounts=[np.abs(row[1::2,mask]-row[::2,mask]).sum(1).tolist() for row in (p,q)])
    windows={}
    for age in PINS:
        future=load_future(root,age,cells)
        rate,mixed=profiles(future)
        targets=np.column_stack((rate,mixed))
        rows=[]
        for z in (0,2):
            direct,scale=terms(c[z:z+2],risk,q[z:z+2])
            out={k:(direct[mask]@targets[mask]).tolist() for k,mask in masks.items()}
            out['normalizer']=(scale@targets).tolist()
            diff=(q[z+1]-q[z])@targets
            np.testing.assert_allclose(np.sum(list(out.values()),0),diff,atol=2e-14)
            rows.append(dict(delta=diff.tolist(),parts=out))
        windows[age]=dict(values=(q@targets).tolist(),weights=rows)
    return dict(starts=STARTS,future=PINS,previous=HISTORY,coverage=coverage,labels=list(OUTCOMES),
                windows=windows,scores=b['scores'])


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])/'target20'/'search'),indent=2,allow_nan=False))
