"""Check a single-trajectory scoring head and a separate geometry-only rule."""
import json
import sys
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from single_data import batches,merge,identity,MODES
from single_fit import (weights,block_sample,comparisons,grouping,difference,rates,
                        projected,choose,scores)
from path_geometry import before


def labels(items):
    return [f'{a}_{b}_{c}' for a in items for b in (1,8) for c in ('flip','variance')]


def audit(rows):
    assert len(rows)==384 and MODES[2]=='random'
    model,selection=choose(merge(rows[:96]),merge(rows[96:192]))
    train=merge(rows[2:192:4])
    cut=np.quantile(scores(train,model),.8,axis=0)
    selection.update(cut=cut.tolist(),random=len(train['age']))
    # Record a reproducible identifier. The validation labels are never refitted.
    fit={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in model.items()}
    selection.update(model=sha256(json.dumps(fit,sort_keys=True).encode()).hexdigest())
    params=np.array([[[*projected(x,model)] for x in rows[192+j::4]] for j in range(4)])
    geom=np.array([[grouping(x,before(x['policy'])) for x in rows[192+j::4]] for j in range(4)])
    bins=np.array([[grouping(x,score>threshold) for score,threshold in
                    zip(scores(x,model).T,cut,strict=True)] for x in rows[194::4]])
    assert params.shape==(4,48,4) and geom.shape==(4,48,2,3,4) and bins.shape==(48,2,2,3,4)
    assert np.array_equal(bins.sum(2),np.repeat(geom[2].sum(1)[:,None],2,axis=1))
    return selection,params,geom,bins


def analyze(selection,terms,geom,bins):
    rng=np.random.default_rng(8542)
    freq=[weights(rng) for _ in MODES]
    points=np.r_[difference(bins.sum(0)).ravel(),rates(terms.sum(1))]
    boot=np.column_stack([difference(block_sample(freq[2],bins)).reshape(10000,-1)]+
                         [rates(f@v) for f,v in zip(freq,terms,strict=True)])
    names=labels(('risk','learned'))+[f'{m}_bound' for m in MODES]
    head=comparisons(names,points,boot)
    assert head['requested']==12
    rng=np.random.default_rng(8641)
    a=difference(geom.sum(1))
    b=np.stack([difference(block_sample(weights(rng),x)) for x in geom],1)
    window=comparisons(labels(MODES),a,b)
    assert window['requested']==16
    return dict(head=dict(seed=8542,selection=selection,projection=terms.tolist(),
                          bins=bins.tolist(),**head),
                geometry=dict(seed=8641,bins=geom.tolist(),**window))


if __name__=='__main__':
    torch.set_num_threads(1)
    rows=list(batches(Path(sys.argv[1]),'probe'))
    ans=analyze(*audit(rows))
    print(json.dumps(dict(**identity('probe'),modes=MODES,**ans),separators=(',',':'),allow_nan=False))
