from pathlib import Path
import sys

import numpy as np

from decay_design import grid
from decay_prefix import compare,divergence,traces,common


def test_boundaries():
    # All lanes begin at 0, stop at step 10. Only lane 2 changes in the other rollout.
    a=np.zeros((4096,7),np.int32)
    a[:,1]=a[:,2]=a[:,6]=np.arange(4096)
    a[:,0]=a[:,3]=10
    a[:,4]=1
    b=a.copy()
    b[2,4]=3
    assert divergence(a,b,9)['first_different_end'] is None
    assert divergence(a,b,10)['first_different_end']==10
    b[2,0]=b[2,3]=4
    b=np.vstack((b,[10,2,99,6,1,0,4096]))
    assert divergence(a,b,3)['first_different_end'] is None
    first=divergence(a,b,4)
    assert first['first_different_end']==4 and first['first_different_start'] is None
    late=divergence(a,b,5)
    assert late['first_different_end']==late['first_different_start']==4
    assert late['starts']==[4096,4097] and late['same_slot']==4096
    b[0,2]=876
    q=divergence(a,b,5)
    assert q['open_mismatch']==1 and q['first_different_start']==0
    assert common(a[:,2],b[:,2])==dict(sizes=[4096,4097],compared=4096,first=0,changed=1)


def real(root):
    import json
    first=66
    ref=json.loads(Path(grid()['history66'].stem+'.json').read_bytes())
    for rank in [0,1]:
        data=traces(root,'history',first,rank,ref)
        d=compare(data,data)
        assert not d['different'] and max(d['tv'])==0
        assert d['before_second']['same_slot']==d['by_issuance']['compared']
        print('SELF',rank,d['before_first']['same_slot'],d['before_second']['same_slot'])


if __name__=='__main__':
    test_boundaries()
    if len(sys.argv)==2:
        real(Path(sys.argv[1]))
    print('DECAY_PREFIX_OK')
