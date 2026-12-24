"""Check both original paths and read, without changing, all eight action scales."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

from fixed_five import verify,SEEDS
from open_trend import identity
from policy_probe import STD
from state_risk import digest,load

ARMS=('official','plain')


def source(root,m,a):
    assert m in ARMS and 60<=a<=70
    f,key,start=identity(m,a)
    path=Path(f+'.json')
    d=json.loads(path.read_bytes())
    assert d['machine']=='original' and d['at']==a*1000
    t=d['training'][key]
    if m=='official' and a==70:
        from stride_source import source as get
    elif m=='plain' and a<=64:
        from grow_suite import source as get
    elif m=='plain' and a>=69:
        from reach_source import source as get
    else:
        from long69_source import source as get
    model,meta=get(root,key)
    assert meta==t and t['sha']==d['totals'][key]['sha']==digest(model)
    assert (t['age'],t['entropy_on'],t['entropy_off'])==(a*1000,(a-start)*1000,0)
    assert [x['seed'] for x in d['records']]==list(SEEDS)
    return model,key,d,digest(path)


def series(root):
    receipts={}
    template=None
    for a in range(60,71):
        scales={}
        rows={}
        for m in ARMS:
            p,key,d,h=source(root,m,a)
            v=verify(d)
            if template is None:
                template=v
            assert v==template
            x=load(p)['actor_state_dict'][STD]
            assert x.shape==(8,) and x.dtype==torch.float32 and torch.isfinite(x).all() and (x>0).all()
            t=d['training'][key]
            if a>60:
                restart=a in ((70,) if m=='official' else (65,69))
                assert t['parent']==receipts[str(a-1)][m]['sha' if restart else 'parent']
            s=x.double().numpy()
            scales[m]=s
            rows[m]=dict(key=key,sha=t['sha'],parent=t['parent'],summary=h,std=s.tolist(),
                         mean7=s[:7].mean(),device=[r['logs'][key]['gpu'] for r in d['records']])
        ratio=scales['plain']/scales['official']
        rows.update(ratio=ratio.tolist(),rms7=float(np.sqrt(np.mean((ratio[:7]-1)**2))),
                    maximum=float(abs(ratio-1).max()))
        receipts[str(a)]=rows
    return receipts


if __name__=='__main__':
    print(json.dumps(series(Path(sys.argv[1])),indent=2,allow_nan=False))
