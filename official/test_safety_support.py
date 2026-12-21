"""Admitted safety events can share resets. Timeout, slot and multiplicity checks."""
import numpy as np
from safety_support import group,by_lineage,partition


def test():
    m=np.array([False,True,False,True])
    starts=np.array([4,3,1,2])
    v=np.zeros((3,4,8),int)
    v[0,1,3]=2
    v[1,2,3]=1
    v[2,3,3]=1
    old=np.zeros_like(v)
    old[1,3,3]=4
    rows=np.array([[10,1,1,1,.5,.4,1],[11,1,1,1,.5,.4,0],[21,2,2,1,1,.9,1],
                   [30,3,3,1,2,1.75,2],[31,4,3,0,.5,.4,1]])
    r=group(m,starts,v,rows,True,(starts,old))
    assert r['raw']==r['used']==3 and r['raw_roots']==r['used_roots']==2
    assert r['used_slots']==2 and r['new_slots']==1 and r['missing_slots']==0
    assert r['raw_on_survivors']==1 and r['raw_on_branches']==2 and r['ordinary_used']==4
    assert r['coefficient_mass']==float(np.float32(.4))*2+1.75
    r=group(m,starts,v,rows,False,(starts,old))
    assert r['used']==2 and r['coefficient_mass']==3
    line=by_lineage(rows,np.ones(4),True)
    assert line['split']['raw']==2 and line['split']['used_roots']==1
    assert line['split']['root_sq']==2*line['split']['leaf_sq']
    assert line['untouched']['raw']==1 and line['retained']['mass']==1.75
    line=by_lineage(rows,np.ones(4),False)
    assert line['split']['mass']==1 and line['retained']['root_sq']==4
    corrupt=rows.copy()
    corrupt[1,4]=2.
    try:
        by_lineage(corrupt,np.ones(4),False)
    except AssertionError:
        pass
    else:
        raise AssertionError('Root crossed categories')
    parts=partition(m,np.array([2,2,4,1]),np.arange(4,dtype=float),starts,v,rows,False,(starts,old))
    assert parts['high',2]['used']==parts['high',2]['used_roots']==1
    assert parts['high',2]['new_slots']==1 and parts['high',1]['ordinary_used']==4
    assert parts['other',4]['raw']==1 and parts['other',4]['collection_mass']==1
    assert parts['other',1]['raw']==parts['high',3]['available']==0
    assert parts['high',1]['weighted_steps']==3
    corrupt=rows.copy()
    # Both affected slots are in the high set but have different tasks.
    corrupt[3,1]=1
    try:
        partition(m,np.array([2,2,4,1]),np.ones(4),starts,v,corrupt,True,None)
    except AssertionError:
        pass
    else:
        raise AssertionError('Root crossed tasks')
    rows[0,6]=0
    r=group(m,starts,v,rows,False)
    assert r['raw_roots']==2 and r['used_roots']==1 and 'ordinary_used' not in r
    bad=v.copy()
    bad[0,1,3]=1
    try:
        group(m,starts,bad,rows,True)
    except AssertionError:
        pass
    else:
        raise AssertionError('Corrupt slot counts accepted')


if __name__=='__main__':
    test()
    print('PASS')
