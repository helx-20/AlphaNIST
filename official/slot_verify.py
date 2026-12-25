"""Verify the fitted probability bytes before scoring either outside panel."""
from pathlib import Path
import json,sys
import numpy as np
from slot_data import Data,sha,stamp,TAGS
from slot_score import evaluate,inference,ORDER

SOURCE='402c7f6a20c988c68421d2b59e6190c7a3f5f1a9dfb35909aa78d95a99873e49'
FIT='3cc9e071bfaf7604ed9d4abc703e85da8bc0e22d9da0b0a727f1ee406fef4a47'


def tables(work,d):
    file=work/'slotFit80.json'
    path=work/'slotQ80.npy'
    assert sha(file)==FIT
    a=json.loads(file.read_bytes())
    assert a['inputs']==SOURCE and a['source']==d.meta['inputs'] and a['fit']==d.gate['data']['fit']['sha']
    b=a['law']
    assert b['source']==stamp(d.q) and b['deciles']==stamp(d.base)
    assert b['combination']==b['grid'][np.argmin(b['cost'])]
    assert sha(path)==a['file']
    p=np.load(path,allow_pickle=False)
    assert p.shape==d.q.shape and p.dtype==np.float64 and stamp(p)==b['sha']
    assert (b['combination']==0.)==np.array_equal(d.base,p)
    return dict(slot=p,deciles=d.base,uniform=np.full_like(p,1./len(p)),original=d.q)


def run(work):
    d=Data(work,SOURCE)
    p=tables(work,d)
    fit=np.unique(d.sample('fit')['slot'])
    out={}
    groups={}
    for tag in TAGS[1:]:
        z=d.sample(tag)
        a,desc=evaluate(z,d.q,p)
        old=np.array(d.gate['data'][tag]['totals'])
        np.testing.assert_allclose(a[:,4:],np.column_stack((old[:,10:13],old[:,4:7],old[:,1:4])),rtol=1.e-11,atol=1.e-8)
        np.testing.assert_array_equal(a[:,0],old[:,0])
        groups[tag]=a
        held=np.unique(z['slot'])
        shared=np.isin(z['slot'],fit)
        out[tag]=dict(roots=len(shared),slots=len(held),shared=int(shared.sum()),
                      shared_slots=int(np.isin(held,fit).sum()),summary=desc,totals=a.tolist())
    return dict(source=SOURCE,fit=FIT,q=stamp(p['slot']),columns=list(ORDER),data=out,
                stats=inference(groups,np.array_equal(p['slot'],d.base)))


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,indent=1))
