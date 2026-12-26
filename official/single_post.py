"""Post-action check. No claim of conditional action variance for this grouping."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from single_data import batches,identity
from single_fit import comparisons,block_sample,weights


def inputs(x):
    assert (x['width']==8).all()
    keep=x['left']==8
    known=x['steps'][keep,0]<=8
    a,b=x['success'][keep,:2].T
    score=np.where(known,1.-a,x['boundary'][keep,0])
    return np.abs(x['prob'][keep]-score),a,b,known


def counts(x,cut):
    score,a,b,done=x
    high=score>cut
    groups=(np.ones(len(a),bool),a>0,a==0,~done)
    def total(mask):
        return [int(mask.sum()),int((mask&(a!=b)).sum())]
    return np.array([[total((high==k)&g) for k in (False,True)] for g in groups])


def calc(x):
    n,y=np.moveaxis(x,-1,0)
    flip=np.divide(y,n,out=np.full(n.shape,np.nan),where=n>0)
    return flip[...,1]-flip[...,0]


def run(rows):
    assert len(rows)==96
    data=[inputs(x) for x in rows]
    train=np.concatenate([x[0] for x in data[:48]])
    cut=float(np.quantile(train,.80))
    sampled=np.array([counts(x,cut) for x in data[48:]])
    assert sampled.shape==(48,4,2,2)
    assert np.array_equal(sampled[:,1]+sampled[:,2],sampled[:,0])
    rng=np.random.default_rng(8543)
    draws=block_sample(weights(rng),sampled)
    out=comparisons(('all','clean','failed','open'),calc(sampled.sum(0)),calc(draws))
    return dict(seed=8543,n_first=len(train),cut=cut,samples=sampled.tolist(),**out)


if __name__=='__main__':
    torch.set_num_threads(1)
    z=run(list(batches(Path(sys.argv[1]),'boot')))
    print(json.dumps(dict(**identity('boot'),**z),separators=(',',':'),allow_nan=False))
