"""Compare the two refit versions at the same 58k policy without changing the replication rule."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

from cool_suite import source
from fixed_five import verify
from grow_progress import same
from grow_suite import matched
from lag_law import PAIRS,ORDER
from lag_stream import MODELS
from long_panel import indicators
from score_bands import sample
from state_risk import digest

LABELS=('second_first','first_flat','second_flat')
assert ORDER==MODELS


def contrasts(panel,ids,reps=5000):
    y=[]
    counts={}
    for name in ORDER:
        states,t=panel[name]
        assert states.shape==ids.shape
        row=indicators(states,t)
        counts[name]={k:int(x.sum()) for k,x in row.items()}
        y.append(np.stack([row[k] for k in ('clean','safety','timeout')],-1).astype(np.int8))
    diff=np.stack([(y[i]-y[j])*[1,-1,-1] for i,j in PAIRS],-2)
    assert np.array_equal(diff[...,0],diff[...,1]+diff[...,2])
    assert np.array_equal(diff[...,0,:],diff[...,2,:]-diff[...,1,:])
    raw=sample(diff.reshape(*ids.shape,9),ids,reps).reshape(reps,3,3)*100.
    assert np.allclose(raw[:,2]-raw[:,1],raw[:,0],rtol=0,atol=1.e-9)
    assert np.allclose(raw[:,:,0],raw[:,:,1]+raw[:,:,2],rtol=0,atol=1.e-9)
    pp=diff.mean((0,1,2))*100
    width=float(np.quantile(np.abs(raw[:,:,0]-pp[:,0]).max(1),.95))
    out={}
    for k,((i,j),label) in enumerate(zip(PAIRS,LABELS,strict=True)):
        a,b=ORDER[i],ORDER[j]
        row=dict(candidate=a,reference=b)
        for z,key in enumerate(('clean','safety','timeout')):
            x=diff[...,k,z]
            delta=int(x.sum())
            assert delta==(1 if key=='clean' else -1)*(counts[a][key]-counts[b][key])
            t=pp[k,z]
            r=dict(net=delta,pp=float(t),interval=np.quantile(raw[:,k,z],[.025,.975]).tolist(),
                   by_task=x.sum((0,2)).tolist(),by_bank=x.sum((1,2)).tolist())
            if z==0:
                r.update(joint=[float(t-width),float(t+width)],wins=int((x==1).sum()),losses=int((x==-1).sum()))
                assert delta==r['wins']-r['losses']
            row[key]=r
        out[label]=row
    return dict(counts=counts,contrasts=out,bootstrap=reps)


def run(root):
    sources={name:source(root,name[:-2]) for name in ORDER}
    report,panel,slots=matched(root,sources,59000)
    data=contrasts(panel,slots)
    verify(report)
    assert len({d['table'] for d in report['training'].values()})==3
    assert len({d['start'] for d in report['training'].values()})==1
    assert len({tuple(x[0] for x in d['first']) for d in report['training'].values()})==1
    check=Path('match65.json')
    ref=json.loads(check.read_bytes())
    same(report,ref,[ORDER[0],ORDER[2]])
    for k in ('clean','safety','timeout'):
        v=data['contrasts']['second_flat'][k]
        a=ref['comparisons']['closed'][k]
        for t in ('net','by_bank','by_task'):
            assert a[t]==v[t]
        np.testing.assert_allclose(a['interval'],v['interval'],rtol=0,atol=1.e-10)
    return dict(**report,**data,matched=digest(check))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,indent=2))
