"""Create a private, ordered binary indicator of all loss starts from verified history."""
import sys
from pathlib import Path
import json,hashlib
import numpy as np


def create(file):
    a=Path('trainAudit119/entries/P80.npz')
    ref=json.loads(Path('caseJoint119.json').read_bytes())
    assert hashlib.sha256(a.read_bytes()).hexdigest()==ref['proof'][a.name]
    with np.load(a,allow_pickle=False) as f:
        h=f['h']
        c=f['c']
    assert len(h)==len(c)==262144 and h[:,1].min()>=2
    mask=(h[:,1]==h[:,2])
    assert mask.sum()==len(ref['rows'])==73
    for j,i in enumerate(np.flatnonzero(mask)):
        d=ref['rows']['H%02d'%(j+1)]
        assert d['history']==h[i].tolist() and d['task']==c[i]%5 and d['label']==c[i]//5
    if not file.exists():
        with file.open('xb') as out:
            out.write(mask.astype(np.uint8).tobytes())
    assert np.array_equal(np.fromfile(file,np.uint8),mask)
    return hashlib.sha256(file.read_bytes()).hexdigest()


if __name__=='__main__':
    print(create(Path(sys.argv[1])))
