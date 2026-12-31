"""Check task counts AND lane identities independently of the batch reshape."""
from pathlib import Path
import sys,json
import numpy as np
from phase_compare import events,SEEDS
from phase_panel import aligned_force
from center_path_panel import aligned_force as centered


def audit(root,key):
    flag=('abnormal','assembly_contact_force','oob','success','time_out')
    expected=np.full((5,5,4096),-1,dtype=np.int8)
    for b,s in enumerate(SEEDS):
        rows=json.loads((root/'fiveBanks'/str(s)/(key+'.json')).read_bytes())['trials']
        assert len(rows)==8
        for i,row in enumerate(rows):
            assert tuple(row['flags'])==flag and len(row['outcome'])==2560
            for j,(ab,f,o,w,t) in enumerate(row['outcome']):
                assert ab or f or o or w or t
                expected[b,j//512,i*512+j%512]=1 if f else 2 if (ab or o) else 0 if w else 3
    y=np.isin(expected,[1,2])
    clean=expected==0
    z=events(root,key,dict(safety=y,timeout=expected==3,clean=clean))
    np.testing.assert_array_equal(z,expected)
    raw=expected==1
    assert (raw.transpose(1,0,2)&~y).any()
    for fn in (aligned_force,centered):
        assert fn(list(raw),y)==raw.sum((0,2)).tolist()
        try:fn(list(raw.transpose(1,0,2)),y)
        except AssertionError:pass
        else:raise AssertionError('transposed banks accepted')
    print(key,int(clean.sum()),int(raw.sum()),int((raw.transpose(1,0,2)&~y).sum()))


if __name__=='__main__':
    root=Path(sys.argv[1])
    for key in ('zyxn87','zyyn87'):audit(root,key)
