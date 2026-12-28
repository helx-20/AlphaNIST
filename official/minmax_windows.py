"""Allocate from the first two historical legs. A separate mode evaluates an existing certificate."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from even_budget import Q,G
from minmax_budget import Portfolio as Budget
from early_visit import read, RECEIPTS, CELL_SHA, COPY_SHA
from dense_bag import N, signature, tally
from dense_exposure import BANK, PARENT, digest
from spread_bag import scores,descriptor


def window(root,seeds,prev=None):
    h=[]
    for s in seeds:
        c,prev,(t,_,_)=read(root,s,prev)
        assert len(c)==N and signature(c)==CELL_SHA and t[:,0].min()>=2
        h.append(t)
    return c%5,h,prev


def history(root):
    task,(a,b),model=window(root,(76,78))
    assert model==PARENT
    h=a+b
    m=tally(task,h[:,0],h[:,1:].sum(1),1)
    assert signature(m)==COPY_SHA and h[:,0].sum()==35728420 and h[:,1:].sum()==979615
    return task,h,m


def compare(g):
    v=scores(g)
    v=np.column_stack([v,v[:,2:5].sum(1)])
    assert np.allclose(v[:,0],v[:,1]+v[:,-1],rtol=1e-14,atol=1e-14)
    return v


def experiment(root,cert=None):
    task,h,m=history(root)
    y=m.copy()
    info=dict(Q=Q,G=G,bank=BANK,base=COPY_SHA,history={str(j):RECEIPTS[j] for j in (76,78)},audit=[])
    for j in range(5):
        ix=task==j
        data=Budget(h[ix],m[ix])
        if cert is None:
            sub,record=data.solve()
        else:
            record=cert['audit'][j]
            sub=data.check(record)
        y[ix]=sub
        info['audit'].append(record)
    info['copies']=signature(y)
    if cert is not None:
        assert info==cert
    return task,h,m,y,info


def summarize(task,rows,mapping):
    a,b=rows
    output={}
    for key,m in mapping.items():
        sums=[]
        for j in range(5):
            keep=task==j
            # Column 5 is the complement of early disagreement for this table.
            def values(v):
                return v[keep][:,[0,1,2,3,4,6]]
            sums.append(descriptor(m[keep],values(a),values(b)))
        output[key]=sums
    return output


def evaluate(root,file):
    cert=json.loads(file.read_bytes())
    task,h,m,y,_=experiment(root,cert)
    t,(a,b),_=window(root,(80,82),PARENT)
    assert np.array_equal(t,task)
    laws={'M':m,'V':y}
    z=compare(h)
    ua,ub=compare(a),compare(b)
    return dict(certificate=digest(file),windows={str(j):RECEIPTS[j] for j in (80,82)},
                metrics=['all','early','next24','after32','timeout','rest'],
                fitted=summarize(task,(z,z),laws),later=summarize(task,(ua,ub),laws))


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])/'target20'/'search'
    mode=sys.argv[2]
    if mode=='fit':
        assert len(sys.argv)==3
        q=experiment(root)[-1]
    else:
        assert mode=='evaluate' and len(sys.argv)==4
        q=evaluate(root,Path(sys.argv[3]))
    print(json.dumps(q,allow_nan=False,indent=2,sort_keys=True))
