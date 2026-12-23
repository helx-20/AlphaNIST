"""Exhaust every possible threshold on small, unbalanced validation examples."""
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import numpy as np

from route_selection import start_sweep,macro,choose,checked_grid


def exhaustive(a,t,y,z,l,m):
    variants=[]
    for threshold in np.unique(a)[::-1][1:]:
        mask=a>threshold
        result=np.where(mask,z,y)
        count=np.bincount(t*3+result,minlength=15).reshape(5,3)
        score=sum(Fraction(int(v[0]),int(v.sum())) for v in count)/5
        variants.append((score,-int(mask.sum()),threshold))
    expected=max(variants) if variants else None
    row=start_sweep(a,t,y,z,l,m)
    assert row['eligible']==len(variants)
    v=row['interior']
    if expected is not None:
        assert (macro(v['by_task']),-v['n'],v['level'])==expected
        assert v['n']==(a>np.float32(v['level'])).sum()
    else:
        assert v is None
    return row


def tests():
    with TemporaryDirectory() as folder:
        p=Path(folder)/'test.json'
        expected={'validation':[1,2],'levels':[.9,.75,.64,.45,.15,.08]}
        p.write_text(json.dumps(expected))
        assert checked_grid(None,p,lambda _:expected)==expected
        altered=json.loads(p.read_text())
        altered['levels'][2]=.63
        p.write_text(json.dumps(altered))
        try:
            checked_grid(None,p,lambda _:expected)
        except AssertionError as e:
            assert 'Thresholds' in str(e)
        else:
            raise AssertionError('Changed threshold passed the old-policy replay')
    lo=np.nextafter(np.float32(.5),np.float32(0))
    hi=np.float32(.5)
    assert np.float32((float(lo)+float(hi))/2)==hi
    a=np.array([lo,hi,hi,lo,hi],np.float32)
    t=np.arange(5)
    y=np.array([0,1,1,0,2])
    z=np.array([1,0,0,2,0])
    l=np.arange(20,25)
    row=exhaustive(a,t,y,z,l,l[::-1])
    assert row['interior']['n']==3 and row['interior']['level']==float(lo)
    assert row['decision']==row['interior'] and row['decision']['success']==5
    constant=exhaustive(np.ones_like(a),t,y,z,l,l)
    assert constant['decision']==constant['new']
    tie=exhaustive(a,t,y,y,l,l)
    assert tie['decision']==tie['old']
    # Three new wins on the largest task cannot outweigh one loss on a task with just one case.
    task=np.r_[np.zeros(9,int),[1,2,3,4]]
    scores=np.array([.9]*3+[.2]*6+[.7,.4,.4,.4],np.float32)
    left=np.r_[[2]*3,[0]*10]
    right=np.r_[[0]*9,2,[0]*3]
    lengths=np.ones(13,dtype=int)
    item=exhaustive(scores,task,left,right,lengths,lengths)
    assert item['decision']['n']==3 and item['decision']['success']==13
    assert choose([item['old'],item['new']])==item['old']
    g=np.random.default_rng(2718)
    for i in range(240):
        n=int(g.integers(6,100))
        t=np.r_[np.arange(5),g.integers(0,5,n-5)]
        a=(g.integers(0,20,n)/19.).astype(np.float32)
        y,z=g.integers(0,3,(2,n))
        l,m=g.integers(1,376,(2,n))
        exhaustive(a,t,y,z,l,m)
    print('ROUTE_SELECTION_OK 240 exact comparisons plus adjacent floats, ties and unbalanced denominators')


if __name__=='__main__':
    tests()
