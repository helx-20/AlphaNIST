"""Recover the existing full unsplit references; no trajectory simulation."""
from pathlib import Path
import json,sys
from hashlib import sha256
import numpy as np
import torch
import slot_limit_read as sr

LIMIT='9c1818e71ec85e29246777942e23dc5b66bf885a38348a03e64d5066c03aa001'
COUNTS=[152208,152506,151639,152182,152356,152202,76237]


def cache(jobs,work,dest):
    assert not dest.exists()
    z=np.load(work/'slotLimit95.npz',allow_pickle=False)
    sr.load(work/'slotLimit95.npz',LIMIT)
    assert z['names'].tolist()==list(sr.HASHES) and z['columns'].tolist()==list(sr.COLS)
    known=z['stats']
    assert known.shape==(7,sr.SIZE,6)
    take=sr.reduce_data
    saved={}
    def capture(s,c,v,b,x):
        k=len(saved)//4
        assert len(s)==COUNTS[k] and x.shape==(288,4)
        ref=take(s,c,v,b,x)
        np.testing.assert_array_equal(ref,known[k])
        for name,u in zip(['slot','steps','value','batch'],[s,c,v,b],strict=True):
            saved[f'{k}_{name}']=u
        return ref
    sr.reduce_data=capture
    try:
        _,q,ids=sr.collect(jobs,work)
    finally:
        sr.reduce_data=take
    assert ids==json.loads(str(z['ids'])) and len(saved)==28 and sum(COUNTS)==989330
    np.testing.assert_array_equal(q,z['q'])
    with dest.open('xb') as f:
        np.savez_compressed(f,**saved)
    print(sha256(dest.read_bytes()).hexdigest(),dest.name)


if __name__=='__main__':
    torch.set_num_threads(1)
    assert len(sys.argv)==4
    cache(*map(Path,sys.argv[1:]))
