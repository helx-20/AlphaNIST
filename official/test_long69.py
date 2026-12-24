"""Test the additional-run namespace and cross-budget contrasts without a new test table."""
from pathlib import Path
import sys

import numpy as np

from long69_report import assignment,analyze,design,collect,PREVIOUS
from long69_source import KINDS,key,device,parse,BANKS


def reject(call,*args):
    try:
        call(*args)
    except (ValueError,AssertionError):
        return
    raise AssertionError(args)


def test():
    seen=set()
    for k in KINDS:
        first=60000 if k=='span' else 65000
        for age in range(first,69001,1000):
            name=key(k,age)
            assert parse(name)==(k,age) and name not in seen
            seen.add(name)
            assert sorted(device(name,s) for s in BANKS) in ([0,0,0,1,1],[0,0,1,1,1])
            group,names,terms=design(k,age)
            assert group==(k,) and name in names
            assert (key(k,68000) in names)==(age>=68000)
            assert PREVIOUS[k]+('59' if k=='span' else '64') in names
            assert len(terms)==1+int(k!='span')+int(age==69000)
    assert len(seen)==25
    for m in ('growplain65','growtree65','adaptive59','even65','moreplain64','moreflat70','span59000'):
        reject(parse,m)
    assert all(assignment('span'+str(a),s)==device('span'+str(a),s)
               for a in range(60,70) if a!=67 for s in BANKS)
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        (Path(d)/'g63vspan67a.out').write_text('PENDING 1 g63vfreq68b span67-8741\nDONE\n')
        reject(assignment,'span67',8741,Path(d))
        reject(assignment,'span67',0,Path(d))
    assert [device('span69',k) for k in BANKS]==[0,1,0,1,0]
    assert [device('moreflat65',k) for k in BANKS]==[1,0,1,0,1]
    assert [device('moretree65',k) for k in BANKS]==[1,0,1,0,1]
    assert [device('moreplain65',k) for k in BANKS]==[0,0,1,0,1]
    _,names,terms=design('all',69000)
    assert len(names)==15 and len(terms)==19
    rng=np.random.default_rng(4500)
    shape=(5,5,4096)
    slots=rng.integers(0,120,size=shape)
    data={}
    for m in names:
        y=rng.integers(0,7,size=shape)
        data[m]=dict(clean=y>1,timeout=y==0,safety=y==1,by100=y>3)
    z=analyze(data,slots,terms,100,'all',69000)
    assert len(z['simultaneous'])==2
    for k in ('moreplain','moretree'):
        assert terms[k+'_relative_gain']=={k+'69':1,'moreflat69':-1,PREVIOUS[k]+'65':-1,'even65':1}
        for metric,rows in z['pairs'].items():
            a=rows[k+'69_minus_moreflat69']['net']
            b=int(data[PREVIOUS[k]+'65'][metric].sum())-int(data['even65'][metric].sum())
            assert rows[k+'_relative_gain']['net']==a-b


if __name__=='__main__':
    test()
    if len(sys.argv)==2:
        r,_,_=collect(Path(sys.argv[1]),(),['adaptive59','growplain63','growtree63'],63000)
        assert [r['totals'][k]['success'] for k in r['order']]==[100834,101113,100941]
    print('additional 25 checkpoints, bindings and budget contrasts passed')
