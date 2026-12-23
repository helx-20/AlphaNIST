"""Change in the success gap vs matched uniform PPO. No re-selection or training inputs."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from fixed_five import STAMP
from global_average import AGES,load_panel
from replica_choice import ORDER,CONTROL,check
from replica_metric import check_slots
from replica_suite import study
from score_bands import sample
from state_risk import digest


def transitions(y):
    """time x training pair x method (control first) x bank x task x lane. Positive = improved."""
    assert y.ndim==6 and y.shape[0]==3 and y.shape[1]>=1 and y.shape[2]>=2
    assert y.shape[3:5]==(5,5) and np.isin(y,[0,1,2]).all()
    result=[]
    for i in (0,1,2):
        # Subtract failures so both improvements add to the change in success.
        z=(y==i).astype(np.int8)*(1 if i==0 else -1)
        result.append(z[:,:,1:]-z[:,:,:1])
    clean,safe,timeout=result
    assert np.array_equal(clean,safe+timeout)
    return clean,safe,timeout


def assess(y,slots,names,reps=5000):
    assert y.shape[2]==len(names)+1 and len(set(names))==len(names) and y.shape[3:]==slots.shape
    clean,safe,timeout=transitions(y)
    # Each lane keeps its training pairs, methods and three checkpoints together.
    arr=clean.mean(1)
    n=len(names)
    x=arr.reshape(3*n,*slots.shape).transpose(1,2,3,0)
    boot=100*sample(x,slots,reps).reshape(reps,3,n)
    gap=arr.sum((2,3,4))
    change=np.diff(arr,axis=0)
    expected=100*np.diff(gap,axis=0)/slots.size
    joint=np.diff(boot,axis=1)
    deviation=np.max(abs(joint-expected),axis=(1,2))
    radius=float(np.percentile(deviation,95))
    result={}
    for j,m in enumerate(names):
        chunks=[]
        for i in (0,1):
            z=change[i,j]
            def diff(a):
                return (a[i+1,:,j].astype(int)-a[i,:,j]).sum((1,2,3))
            net=diff(clean)
            a,b=diff(safe),diff(timeout)
            assert np.array_equal(a+b,net)
            assert np.mean(net)==z.sum()==gap[i+1,j]-gap[i,j]
            v=expected[i,j]
            chunks.append(dict(start=AGES[i],end=AGES[i+1],net=net.tolist(),average=float(np.mean(net)),
                               fewer_safety=a.tolist(),fewer_timeouts=b.tolist(),tasks=z.sum((0,2)).tolist(),
                               tables=z.sum((1,2)).tolist(),pp=float(v),
                               individual=np.percentile(joint[:,i,j],[2.5,97.5]).tolist(),
                               simultaneous=[float(v-radius),float(v+radius)]))
        result[m]=dict(net=clean[:,:,j].sum((2,3,4)).tolist(),average=gap[:,j].tolist(),
                       ci=np.percentile(boot[:,:,j],[2.5,97.5],axis=0).T.tolist(),
                       mean_ci=np.percentile(boot[:,:,j].mean(1),[2.5,97.5]).tolist(),changes=chunks)
    return dict(reps=reps,radius=radius,comparisons=2*n,rows=result)


def screening(root):
    series=[load_panel(root,k,'catalog') for k in AGES]
    panels,slots,proofs,reports=zip(*series,strict=True)
    assert all(np.array_equal(z,slots[0]) for z in slots)
    y=np.stack([np.stack([panel[m][0] for m in (CONTROL,*ORDER)]) for panel in panels])[:,None]
    a=Path('catalogAverage63.json')
    avg=json.loads(a.read_bytes())
    assert list(proofs)==avg['sources'] and avg['manifest']==STAMP and list(AGES)==avg['ages']
    out=assess(y,slots[0],ORDER)
    for m,r in out['rows'].items():
        key=m+'_minus_'+CONTROL
        v=avg['pairs'][key]
        assert r['average']==v['clean']['net']
        np.testing.assert_allclose(r['mean_ci'],v['clean']['mean']['macro']['interval'],atol=1.e-10,rtol=0)
        for k,report in enumerate(reports):
            net=report['pairs'][key]['outcomes']['clean']
            np.testing.assert_allclose(r['ci'][k],net['macro']['interval'],atol=1.e-10,rtol=0)
        for i,c in enumerate(r['changes']):
            for before,after in [('safety','fewer_safety'),('timeout','fewer_timeouts')]:
                assert v[before]['net'][i]-v[before]['net'][i+1]==c[after][0]
    return out,slots[0],[66],digest(a)


def confirmation(root,number,winner):
    f=Path(f'replicaStability{number}.json')
    path=Path(f'replicaRound{number}.json')
    st=json.loads(f.read_bytes())
    end=json.loads(path.read_bytes())
    assert st['endpoint']==digest(path) and end['selected']==st['selected']==winner
    assert list(AGES)==st['ages'] and st['seeds']==end['seeds']
    reports,panels,slots=zip(*(study(root,number,t) for t in AGES),strict=True)
    assert all(np.array_equal(z,slots[0]) for z in slots)
    assert all(end[k]==v for k,v in reports[2].items())
    for a,b in zip(st['stages'],reports[:2],strict=True):
        assert all(v==b[k] for k,v in a.items())
    out=assess(np.stack(panels)[:,:,:,0],slots[0],[winner])
    r=out['rows'][winner]
    assert r['net']==st['net'] and r['net'][-1]==[v['net'] for v in end['effect']['pairs']]
    np.testing.assert_allclose(r['mean_ci'],st['intervals']['mean']['macro']['interval'],atol=1.e-10,rtol=0)
    np.testing.assert_allclose(r['ci'][-1],end['effect']['ci']['macro']['interval'],atol=1.e-10,rtol=0)
    return out,slots[0],st['seeds'],digest(f)


def run(root,number):
    assert number in (0,1,2)
    file=Path('replicaChoice63.json')
    m=check(json.loads(file.read_bytes()))
    d,slots,seeds,ref=confirmation(root,number,m) if number else screening(root)
    check_slots(slots)
    return dict(selected=m,manifest=STAMP,choice=digest(file),round=number,ages=list(AGES),
                seeds=seeds,report=ref,**d)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))
